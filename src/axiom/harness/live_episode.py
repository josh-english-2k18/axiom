"""Live blinded investigation runner executing a policy against real hardware probes.

Strictly preserves the blinding boundary:
- BlindedCaseRegistry resolves `case_id -> InjectedFaultConfig` ONLY inside the runner.
- The policy receives ONLY sanitized Observations (symbol, metrics, execution_cost) and never
  sees fault names, ground-truth labels, or fault configs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from axiom.core.benchmark import BENCHMARK_STATES, build_default_loss_matrix
from axiom.core.models import (
    DEFAULT_OUTCOME_ALPHABET,
    EvidenceLedger,
    InferenceCost,
    InvestigationStep,
)
from axiom.faults.injector import BlindedCaseRegistry
from axiom.harness.runner import execute_action
from axiom.planner.channel import ObservationChannel
from axiom.planner.policies import (
    AxiomRolloutPolicy,
    EC2Policy,
    GreedyIGCostPolicy,
    InvestigativePolicy,
    PlannerState,
    make_terminal_decision,
)


def run_live_blinded_episode(
    *,
    channel: ObservationChannel,
    policy: InvestigativePolicy,
    registry: BlindedCaseRegistry,
    case_id: str,
    prior: np.ndarray,
    budget: float,
    eval_seed: int,
    device: str = "cuda:0",
    max_steps: int = 12,
    loss_scale: float = 1.0,
) -> EvidenceLedger:
    """Run one blinded investigation on live PyTorch/CUDA/DDP hardware with held-out eval_seed."""
    ordered_states = tuple(
        {s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in channel.state_ids
    )
    loss_matrix = build_default_loss_matrix(
        ordered_states,
        l_fn_crit=100.0 * loss_scale,
        l_fn_perf=50.0 * loss_scale,
        l_fp=15.0 * loss_scale,
        l_mis_near_crit=20.0 * loss_scale,
        l_mis_far_crit=40.0 * loss_scale,
        l_mis_near_perf=15.0 * loss_scale,
        l_mis_far_perf=30.0 * loss_scale,
        l_esc_healthy=8.0 * loss_scale,
        l_esc_fault=10.0 * loss_scale,
    )
    symbol_to_idx = {sym: i for i, sym in enumerate(DEFAULT_OUTCOME_ALPHABET)}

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

    # Resolve hidden fault ONLY inside runner dispatch (never passed to policy)
    hidden_fault = registry.resolve(case_id)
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

        if choice.stop or choice.action_idx is None:
            final_decision = choice.decision or make_terminal_decision(belief, loss_matrix)
            break

        a_idx = choice.action_idx
        spec = channel.action_specs[a_idx]
        obs = execute_action(
            action_id=spec.action_id,
            fault=hidden_fault,
            seed=eval_seed + step_idx * 37,
            device_str=device,
            case_id=case_id,
            repeat_index=counts[a_idx],
        )
        y_idx = symbol_to_idx[obs.symbol]
        post, marginal = channel.bayes_update(belief, a_idx, y_idx)
        log_ml_delta = float(np.log(max(marginal, 1e-300)))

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
        belief = post

    if final_decision is None:
        final_decision = make_terminal_decision(belief, loss_matrix)
    ledger.decision = final_decision
    return ledger


def main() -> None:
    parser = argparse.ArgumentParser(description="Run blinded live hardware validation episodes.")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--policy", default="P4_AXIOM_ROLLOUT", choices=["P1_GREEDY_IG", "P3_EC2", "P4_AXIOM_ROLLOUT"])
    parser.add_argument("--states", default="ALL", help="Comma-separated state IDs or ALL")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--budget", type=float, default=30.0)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--loss-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=3100, help="Held-out evaluation seed (>=3000)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ch = ObservationChannel.load_json(args.channel)
    ordered_states = tuple(
        {s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in ch.state_ids
    )
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}
    s_l = args.loss_scale
    loss_matrix = build_default_loss_matrix(
        ordered_states,
        l_fn_crit=100.0 * s_l,
        l_fn_perf=50.0 * s_l,
        l_fp=15.0 * s_l,
        l_mis_near_crit=20.0 * s_l,
        l_mis_far_crit=40.0 * s_l,
        l_mis_near_perf=15.0 * s_l,
        l_mis_far_perf=30.0 * s_l,
        l_esc_healthy=8.0 * s_l,
        l_esc_fault=10.0 * s_l,
    )

    if args.policy == "P1_GREEDY_IG":
        policy: InvestigativePolicy = GreedyIGCostPolicy(ch, loss_matrix, max_steps=args.max_steps)
    elif args.policy == "P3_EC2":
        policy = EC2Policy(ch, loss_matrix, max_steps=args.max_steps)
    else:
        policy = AxiomRolloutPolicy(
            ch, loss_matrix, lookahead_depth=2, beam_width=6, rollout_max_steps=2, max_steps=args.max_steps
        )

    test_states = (
        list(ch.state_ids)
        if args.states == "ALL"
        else [s.strip() for s in args.states.split(",")]
    )
    prior = np.full(ch.num_states, 1.0 / ch.num_states, dtype=np.float64)
    registry = BlindedCaseRegistry()
    records = []
    exact_hits = 0

    for idx, sid in enumerate(test_states):
        case_id = registry.register_case(sid)
        ledger = run_live_blinded_episode(
            channel=ch,
            policy=policy,
            registry=registry,
            case_id=case_id,
            prior=prior,
            budget=args.budget,
            eval_seed=args.seed + idx * 101,
            device=args.device,
            max_steps=args.max_steps,
            loss_scale=args.loss_scale,
        )
        gt = registry.reveal_ground_truth(case_id)
        dec = ledger.decision.decision_id if ledger.decision else "NONE"
        is_healthy = gt in healthy_ids
        correct = (is_healthy and dec == "ACCEPT") or ((not is_healthy) and dec == f"DIAGNOSE:{gt}")
        if correct:
            exact_hits += 1
        actions_seq = [f"{s.action_id}:{s.observation.symbol}" for s in ledger.steps]
        print(
            f"{'OK  ' if correct else 'MISS'} | true={gt} | dec={dec:12s} | "
            f"steps={len(ledger.steps)} | wall={ledger.total_wall_seconds:5.2f}s | "
            f"shadow=${ledger.total_execution_shadow_usd:.5f} | trace={' -> '.join(actions_seq)}",
            flush=True,
        )
        records.append(
            {
                "true_state": gt,
                "correct": correct,
                "ledger": ledger.model_dump(mode="json"),
            }
        )

    print(f"\nLive blinded accuracy ({args.policy}): {exact_hits}/{len(test_states)} ({exact_hits/len(test_states):.1%})")
    if args.out:
        Path(args.out).write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
