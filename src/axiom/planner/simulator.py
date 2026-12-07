"""Blinded Monte Carlo episode runner and paired policy comparison harness."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import numpy as np

from axiom.core.models import (
    EvidenceLedger,
    ExecutionCost,
    InferenceCost,
    InvestigationStep,
    LossMatrix,
    Observation,
)
from axiom.planner.channel import ObservationChannel
from axiom.planner.policies import InvestigativePolicy, PlannerState, make_terminal_decision


@dataclass(frozen=True)
class EpisodeMetrics:
    case_id: str
    policy_id: str
    true_state_id: str
    decision_id: str
    num_steps: int
    execution_cost: float
    terminal_loss: float
    total_cost: float
    exact_correct: bool
    escalated: bool
    false_positive: bool
    false_negative: bool
    planner_cpu_seconds: float


@dataclass(frozen=True)
class PolicySummary:
    policy_id: str
    episodes: int
    mean_total_cost: float
    ci95_total_cost: tuple[float, float]
    mean_execution_cost: float
    mean_terminal_loss: float
    mean_steps: float
    exact_accuracy: float
    escalation_rate: float
    false_positive_rate: float
    false_negative_rate: float


def run_simulated_episode(
    *,
    channel: ObservationChannel,
    loss_matrix: LossMatrix,
    policy: InvestigativePolicy,
    true_state_idx: int,
    prior: np.ndarray,
    budget: float,
    rng: np.random.Generator,
    healthy_indices: set[int],
    max_steps: int = 12,
) -> tuple[EvidenceLedger, EpisodeMetrics]:
    """Execute one blinded episode against the empirical observation channel."""
    case_id = f"case_{uuid.uuid4().hex[:10]}"
    belief = prior.astype(np.float64).copy()
    belief /= belief.sum()
    counts = [0] * channel.num_actions
    remaining = float(budget)
    ledger = EvidenceLedger(
        case_id=case_id,
        policy_id=policy.policy_id,
        state_ids=list(channel.state_ids),
        prior=belief.tolist(),
    )

    total_exec_cost = 0.0
    total_planner_sec = 0.0
    final_decision = None

    for step_idx in range(max_steps):
        state = PlannerState(
            belief=belief,
            action_counts=tuple(counts),
            remaining_budget=remaining,
            steps_taken=step_idx,
        )
        t0 = time.perf_counter()
        choice = policy.select(state)
        dt_plan = time.perf_counter() - t0
        total_planner_sec += dt_plan

        if choice.stop or choice.action_idx is None:
            final_decision = choice.decision or make_terminal_decision(belief, loss_matrix)
            break

        a_idx = choice.action_idx
        spec = channel.action_specs[a_idx]
        if spec.nominal_cost > remaining + 1e-12:
            final_decision = make_terminal_decision(belief, loss_matrix)
            break

        k_y = len(spec.outcome_alphabet)
        probs_true = channel.probs[a_idx, true_state_idx, :k_y]
        y_idx = int(rng.choice(k_y, p=probs_true))
        symbol = spec.outcome_alphabet[y_idx]

        post, marginal = channel.bayes_update(belief, a_idx, y_idx)
        log_ml_delta = float(np.log(max(marginal, 1e-300)))

        obs = Observation(
            case_id=case_id,
            action_id=spec.action_id,
            repeat_index=counts[a_idx],
            symbol=symbol,
            execution_cost=ExecutionCost(
                wall_seconds=spec.nominal_cost,
                shadow_usd=spec.nominal_cost,
            ),
        )
        ledger.steps.append(
            InvestigationStep(
                step_index=step_idx,
                action_id=spec.action_id,
                observation=obs,
                inference_cost=InferenceCost(planner_cpu_seconds=dt_plan),
                belief_before=belief.tolist(),
                belief_after=post.tolist(),
                log_marginal_likelihood_delta=log_ml_delta,
                policy_metadata=dict(choice.metadata),
            )
        )
        ledger.cumulative_log_marginal_likelihood += log_ml_delta

        counts[a_idx] += 1
        remaining -= spec.nominal_cost
        total_exec_cost += spec.nominal_cost
        belief = post

    if final_decision is None:
        final_decision = make_terminal_decision(belief, loss_matrix)
    ledger.decision = final_decision

    true_state_id = channel.state_ids[true_state_idx]
    term_loss = loss_matrix.loss(final_decision.decision_id, true_state_id)
    is_healthy = true_state_idx in healthy_indices
    decided_accept = final_decision.decision_id == "ACCEPT"
    escalated = final_decision.decision_id == "ESCALATE"

    exact_correct = (is_healthy and decided_accept) or (
        (not is_healthy) and final_decision.decision_id == f"DIAGNOSE:{true_state_id}"
    )
    false_positive = is_healthy and (not decided_accept) and (not escalated)
    false_negative = (not is_healthy) and decided_accept

    metrics = EpisodeMetrics(
        case_id=case_id,
        policy_id=policy.policy_id,
        true_state_id=true_state_id,
        decision_id=final_decision.decision_id,
        num_steps=len(ledger.steps),
        execution_cost=total_exec_cost,
        terminal_loss=term_loss,
        total_cost=total_exec_cost + term_loss,
        exact_correct=exact_correct,
        escalated=escalated,
        false_positive=false_positive,
        false_negative=false_negative,
        planner_cpu_seconds=total_planner_sec,
    )
    return ledger, metrics


def paired_policy_comparison(
    *,
    channel: ObservationChannel,
    loss_matrix: LossMatrix,
    policies: list[InvestigativePolicy],
    prior: np.ndarray,
    budget: float,
    num_episodes: int,
    seed: int = 3000,
    healthy_state_ids: set[str] | None = None,
    max_steps: int = 12,
) -> dict[str, PolicySummary]:
    """Evaluate all policies on paired latent states with bootstrap 95% confidence intervals."""
    rng_states = np.random.default_rng(seed)
    sampled_states = rng_states.choice(channel.num_states, size=num_episodes, p=prior)
    healthy_set = healthy_state_ids or set()
    healthy_indices = {i for i, sid in enumerate(channel.state_ids) if sid in healthy_set}

    summaries: dict[str, PolicySummary] = {}
    for policy in policies:
        rng_ep = np.random.default_rng(seed + 10_000)
        ep_metrics: list[EpisodeMetrics] = []
        for s_idx in sampled_states:
            _, m = run_simulated_episode(
                channel=channel,
                loss_matrix=loss_matrix,
                policy=policy,
                true_state_idx=int(s_idx),
                prior=prior,
                budget=budget,
                rng=rng_ep,
                healthy_indices=healthy_indices,
                max_steps=max_steps,
            )
            ep_metrics.append(m)

        totals = np.array([m.total_cost for m in ep_metrics], dtype=np.float64)
        execs = np.array([m.execution_cost for m in ep_metrics], dtype=np.float64)
        losses = np.array([m.terminal_loss for m in ep_metrics], dtype=np.float64)
        steps = np.array([m.num_steps for m in ep_metrics], dtype=np.float64)

        # Bootstrap 95% CI on mean total cost
        rng_boot = np.random.default_rng(seed + 99_999)
        boot_means = np.mean(
            rng_boot.choice(totals, size=(1000, len(totals)), replace=True), axis=1
        )
        ci_low, ci_high = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

        n_healthy = sum(1 for s in sampled_states if int(s) in healthy_indices)
        n_fault = len(sampled_states) - n_healthy
        fp_rate = sum(1 for m in ep_metrics if m.false_positive) / max(1, n_healthy)
        fn_rate = sum(1 for m in ep_metrics if m.false_negative) / max(1, n_fault)

        summaries[policy.policy_id] = PolicySummary(
            policy_id=policy.policy_id,
            episodes=num_episodes,
            mean_total_cost=float(totals.mean()),
            ci95_total_cost=(ci_low, ci_high),
            mean_execution_cost=float(execs.mean()),
            mean_terminal_loss=float(losses.mean()),
            mean_steps=float(steps.mean()),
            exact_accuracy=float(np.mean([m.exact_correct for m in ep_metrics])),
            escalation_rate=float(np.mean([m.escalated for m in ep_metrics])),
            false_positive_rate=float(fp_rate),
            false_negative_rate=float(fn_rate),
        )
    return summaries
