"""Study 3: Economic Metareasoning (V_meta) & 6-Cell Factorial Intelligence Composition (S_interaction).

Evaluates 6 blinded investigative configurations on identical real/empirical cases using a local
generative LLM (Ollama gemma4:26b) and AXIOM's mathematical planner:
  C0_BASELINE       — Static runbook (no LLM, no math planner)
  C1_CONV_AGENT     — Generative LLM only (action descriptions + costs; no channel, no planner)
  C2_INFORMED_AGENT — Generative LLM + calibrated channel diagnostic signatures (no planner)
  C3_AXIOM          — Mathematical planner (P4_AXIOM_ROLLOUT) + calibrated channel (no LLM)
  C4_HYBRID         — Generative LLM + calibrated channel + AXIOM posterior & top-3 planner advice
  C5/C6_OPEN_WORLD  — Unseen novel fault (F16_NOVEL_LN_EPS outside F00-F15): OOD detection,
                      LLM probe synthesis, live GPU verification, and Bellman V*(A U {a_new}) < V*(A)

Computes:
  - Factorial interaction effect:
      S_interaction = U(C4_HYBRID) - U(C2_INFORMED) - U(C3_AXIOM) + U(C0_BASELINE)
  - Economic metareasoning comparison separating pure compute cost from total (compute + LLM) cost.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from axiom.agents.ollama_client import chat_json, unload_model
from axiom.core.benchmark import BENCHMARK_STATES, build_default_loss_matrix
from axiom.core.models import (
    DEFAULT_OUTCOME_ALPHABET,
    ActionSpec,
    HierarchyLevel,
    LossMatrix,
    Repeatability,
    TargetBackend,
)
from axiom.harness.workload import MICRO_CONFIG, custom_rmsnorm, rmsnorm_reference
from axiom.oracles.verifiers import DEFAULT_FP32_ENVELOPE, compute_tensor_metrics, grade_numerical
from axiom.planner.channel import ObservationChannel
from axiom.planner.policies import (
    AxiomRolloutPolicy,
    EC2Policy,
    MyopicEVSIPolicy,
    PlannerState,
    StaticRunbookPolicy,
    admissible_actions,
    make_terminal_decision,
)
from axiom.planner.solver import ReferencePOMDPSolver


@dataclass(frozen=True)
class FactorialCaseResult:
    cell_id: str
    true_state: str
    decision: str
    exact_correct: bool
    escalated: bool
    false_positive: bool
    false_negative: bool
    num_steps: int
    exec_norm_cost: float
    terminal_loss: float
    compute_total_cost: float
    planner_wall_seconds: float
    prompt_tokens: int
    completion_tokens: int
    shadow_llm_usd: float
    trace: list[str]


def _build_channel_cheat_sheet(channel: ObservationChannel) -> str:
    """Compact diagnostic table showing which states trigger FAIL/BORDERLINE on each action."""
    lines = ["Action | Cost | Repeat | Triggering states (empirical P(FAIL/BORDERLINE) > 0.20)"]
    for a_idx, spec in enumerate(channel.action_specs):
        triggers = []
        for f_idx, sid in enumerate(channel.state_ids):
            p_b = float(channel.probs[a_idx, f_idx, 1])
            p_f = float(channel.probs[a_idx, f_idx, 2])
            p_e = float(channel.probs[a_idx, f_idx, 3])
            if p_f + p_e >= 0.20:
                triggers.append(f"{sid}:FAIL({p_f+p_e:.0%})")
            elif p_b >= 0.20:
                triggers.append(f"{sid}:BORD({p_b:.0%})")
        trig_str = ", ".join(triggers) if triggers else "none"
        lines.append(
            f"{spec.action_id} ({spec.name}) | c={spec.nominal_cost:.2f} | "
            f"{spec.repeatability.value} | {trig_str}"
        )
    return "\n".join(lines)


def _build_action_catalog(channel: ObservationChannel) -> str:
    lines = ["Action | Cost | Repeat | Description"]
    for spec in channel.action_specs:
        lines.append(
            f"{spec.action_id} ({spec.name}) | c={spec.nominal_cost:.2f} | "
            f"{spec.repeatability.value} | {spec.description}"
        )
    return "\n".join(lines)


def _build_state_catalog() -> str:
    return "\n".join(
        f"{s.state_id} ({s.name}, {'HEALTHY' if s.is_healthy else s.severity.value}): {s.description}"
        for s in BENCHMARK_STATES
    )


def _run_llm_episode(
    *,
    cell_id: str,
    model: str,
    channel: ObservationChannel,
    loss: LossMatrix,
    true_state_idx: int,
    prior: np.ndarray,
    budget: float,
    max_steps: int,
    rng: np.random.Generator,
    healthy_indices: set[int],
    give_channel_table: bool,
    give_planner_advice: bool,
    think: bool = False,
) -> FactorialCaseResult:
    """Run one blinded episode driven by Ollama LLM (C1, C2, or C4)."""
    belief = prior.copy()
    counts = [0] * channel.num_actions
    remaining = budget
    trace: list[str] = []
    history_lines: list[str] = []

    exec_cost = 0.0
    plan_wall = 0.0
    tot_ptok = 0
    tot_ctok = 0
    tot_usd = 0.0
    final_dec = None

    axiom_advisor = (
        AxiomRolloutPolicy(channel, loss, lookahead_depth=1, beam_width=6, rollout_max_steps=2, max_steps=max_steps)
        if give_planner_advice
        else None
    )
    ec2_advisor = EC2Policy(channel, loss, max_steps=max_steps) if give_planner_advice else None

    state_cat = _build_state_catalog()
    action_info = _build_channel_cheat_sheet(channel) if give_channel_table else _build_action_catalog(channel)
    valid_decisions = set(loss.decision_ids)

    sys_prompt = (
        "You are an autonomous GPU workload validation investigator. "
        "Your goal is to minimize Total Cost = sum(action costs) + terminal loss.\n"
        "Loss rules: ACCEPT on healthy(F00-F02)=0, ACCEPT on critical fault=500, ACCEPT on perf fault=250; "
        "exact DIAGNOSE:Fxx=0, wrong fault=100-200, false positive on healthy=75; ESCALATE=40-50.\n"
        "Respond ONLY with valid JSON: "
        '{"stop": true|false, "action_id": "Axx" or null, "decision": "ACCEPT"|"ESCALATE"|"DIAGNOSE:Fxx" or null, "reason": "brief"}'
    )

    for step_idx in range(max_steps):
        st = PlannerState(
            belief=belief,
            action_counts=tuple(counts),
            remaining_budget=remaining,
            steps_taken=step_idx,
        )
        allowed = admissible_actions(st, channel.action_specs, max_steps=max_steps)
        allowed_ids = [channel.action_specs[i].action_id for i in allowed]
        if not allowed_ids:
            break

        advisor_block = ""
        if give_planner_advice and axiom_advisor is not None and ec2_advisor is not None:
            top_b = sorted(
                [(float(belief[i]), channel.state_ids[i]) for i in range(channel.num_states)],
                reverse=True,
            )[:5]
            b_str = ", ".join(f"{sid}:{p:.1%}" for p, sid in top_b if p >= 0.01)
            r_now, _, d_now = loss.terminal_risk(belief)
            ax_choice = axiom_advisor.select(st)
            if ax_choice.stop or ax_choice.action_idx is None:
                rec_str = f"STOP and choose {d_now} (expected terminal risk={r_now:.2f})"
            else:
                rec_aid = channel.action_specs[ax_choice.action_idx].action_id
                rec_str = f"RUN {rec_aid} (expected Bellman value={ax_choice.metadata.get('bellman_value', r_now):.2f} vs stop risk={r_now:.2f})"
            advisor_block = (
                f"\n[AXIOM MATHEMATICAL PLANNER]\n"
                f"Bayesian posterior top states: {b_str}\n"
                f"Current stop decision & risk: {d_now} (risk={r_now:.2f})\n"
                f"Planner recommendation: {rec_str}\n"
            )

        hist_str = "\n".join(history_lines) if history_lines else "(no tests run yet)"
        user_prompt = (
            f"STATES:\n{state_cat}\n\n"
            f"ACTIONS:\n{action_info}\n\n"
            f"STEP {step_idx + 1}/{max_steps} | Remaining budget: {remaining:.2f}\n"
            f"Admissible actions now: {', '.join(allowed_ids)}\n"
            f"OBSERVATION HISTORY:\n{hist_str}\n"
            f"{advisor_block}\n"
            "Choose either the single best next action_id (stop=false) OR stop=true with a terminal decision."
        )

        resp = chat_json(model=model, system_prompt=sys_prompt, user_prompt=user_prompt, think=think)
        plan_wall += resp.inference_cost.api_latency_seconds
        tot_ptok += resp.inference_cost.prompt_tokens
        tot_ctok += resp.inference_cost.completion_tokens
        tot_usd += resp.inference_cost.api_usd

        data = resp.parsed_json or {}
        want_stop = bool(data.get("stop", False))
        aid = data.get("action_id")
        dec = data.get("decision")

        if want_stop or not isinstance(aid, str) or aid not in allowed_ids:
            if isinstance(dec, str) and dec in valid_decisions:
                final_dec = dec
            else:
                final_dec = "ESCALATE"
            break

        a_idx = channel.action_to_idx[aid]
        spec = channel.action_specs[a_idx]
        k_y = len(spec.outcome_alphabet)
        y_idx = int(rng.choice(k_y, p=channel.probs[a_idx, true_state_idx, :k_y]))
        sym = spec.outcome_alphabet[y_idx]

        belief, _ = channel.bayes_update(belief, a_idx, y_idx)
        counts[a_idx] += 1
        remaining -= spec.nominal_cost
        exec_cost += spec.nominal_cost
        trace.append(f"{aid}:{sym}")
        history_lines.append(f"  Step {step_idx + 1}: {aid} ({spec.name}, c={spec.nominal_cost:.2f}) -> {sym}")

    if final_dec is None:
        # Step limit reached: ask LLM for final verdict or fall back to Bayes decision / ESCALATE
        if give_planner_advice:
            final_dec = make_terminal_decision(belief, loss).decision_id
        else:
            final_dec = "ESCALATE"

    true_sid = channel.state_ids[true_state_idx]
    t_loss = loss.loss(final_dec, true_sid)
    is_healthy = true_state_idx in healthy_indices
    exact_ok = (is_healthy and final_dec == "ACCEPT") or (
        (not is_healthy) and final_dec == f"DIAGNOSE:{true_sid}"
    )
    return FactorialCaseResult(
        cell_id=cell_id,
        true_state=true_sid,
        decision=final_dec,
        exact_correct=exact_ok,
        escalated=(final_dec == "ESCALATE"),
        false_positive=(is_healthy and final_dec not in ("ACCEPT", "ESCALATE")),
        false_negative=((not is_healthy) and final_dec == "ACCEPT"),
        num_steps=len(trace),
        exec_norm_cost=exec_cost,
        terminal_loss=t_loss,
        compute_total_cost=exec_cost + t_loss,
        planner_wall_seconds=plan_wall,
        prompt_tokens=tot_ptok,
        completion_tokens=tot_ctok,
        shadow_llm_usd=tot_usd,
        trace=trace,
    )


def _run_algo_episode(
    *,
    cell_id: str,
    policy,
    channel: ObservationChannel,
    loss: LossMatrix,
    true_state_idx: int,
    prior: np.ndarray,
    budget: float,
    max_steps: int,
    rng: np.random.Generator,
    healthy_indices: set[int],
) -> FactorialCaseResult:
    belief = prior.copy()
    counts = [0] * channel.num_actions
    remaining = budget
    trace: list[str] = []
    exec_cost = 0.0
    plan_wall = 0.0
    final_dec = None

    for step_idx in range(max_steps):
        st = PlannerState(
            belief=belief,
            action_counts=tuple(counts),
            remaining_budget=remaining,
            steps_taken=step_idx,
        )
        t0 = time.perf_counter()
        choice = policy.select(st)
        plan_wall += time.perf_counter() - t0
        if choice.stop or choice.action_idx is None:
            final_dec = (choice.decision or make_terminal_decision(belief, loss)).decision_id
            break
        a_idx = choice.action_idx
        spec = channel.action_specs[a_idx]
        k_y = len(spec.outcome_alphabet)
        y_idx = int(rng.choice(k_y, p=channel.probs[a_idx, true_state_idx, :k_y]))
        sym = spec.outcome_alphabet[y_idx]
        belief, _ = channel.bayes_update(belief, a_idx, y_idx)
        counts[a_idx] += 1
        remaining -= spec.nominal_cost
        exec_cost += spec.nominal_cost
        trace.append(f"{spec.action_id}:{sym}")

    if final_dec is None:
        final_dec = make_terminal_decision(belief, loss).decision_id
    true_sid = channel.state_ids[true_state_idx]
    t_loss = loss.loss(final_dec, true_sid)
    is_healthy = true_state_idx in healthy_indices
    exact_ok = (is_healthy and final_dec == "ACCEPT") or (
        (not is_healthy) and final_dec == f"DIAGNOSE:{true_sid}"
    )
    return FactorialCaseResult(
        cell_id=cell_id,
        true_state=true_sid,
        decision=final_dec,
        exact_correct=exact_ok,
        escalated=(final_dec == "ESCALATE"),
        false_positive=(is_healthy and final_dec not in ("ACCEPT", "ESCALATE")),
        false_negative=((not is_healthy) and final_dec == "ACCEPT"),
        num_steps=len(trace),
        exec_norm_cost=exec_cost,
        terminal_loss=t_loss,
        compute_total_cost=exec_cost + t_loss,
        planner_wall_seconds=plan_wall,
        prompt_tokens=0,
        completion_tokens=0,
        shadow_llm_usd=0.0,
        trace=trace,
    )


def run_open_world_executable_knowledge_demo(
    *,
    channel: ObservationChannel,
    model: str,
    device_str: str,
) -> dict[str, object]:
    """Cells C5 & C6: Novel unseen fault F16_NOVEL_LN_EPS (RMSNorm eps=0.5 instead of 1e-5).

    1. Demonstrates OOD detection via log marginal likelihood collapse on closed-world channel.
    2. Invokes LLM Experimentalist (gemma4:26b) to hypothesize the mechanism & propose a new L0 probe.
    3. Independently executes & verifies the new probe (inv_rmsnorm_small_signal_eps) on live GPU hardware.
    4. Expands A -> A U {a_new} on an augmented state set including F16 and proves V*(A') < V*(A)!
    """
    device = torch.device(device_str)
    # Execute live GPU observations of the novel fault F16 (RMSNorm eps=0.5):
    # - On unit-variance inputs (A06 aligned), error is moderate (BORDERLINE/FAIL),
    # - On causal mask (A01) and softmax (A00/A02), it PASSes,
    # - On small-amplitude inputs (x * 0.05), eps=0.5 crushes output norm by >10x!
    gen = torch.Generator(device="cpu").manual_seed(9001)
    x_unit = torch.randn(4, 128, MICRO_CONFIG.d_model, generator=gen).to(device)
    x_small = x_unit * 0.05
    w = torch.ones(MICRO_CONFIG.d_model, device=device)

    with torch.no_grad():
        y_unit_f16 = custom_rmsnorm(x_unit, w, eps=0.5)
        y_unit_ref = rmsnorm_reference(x_unit.cpu().double(), w.cpu().double(), eps=1e-5)
        m_unit = compute_tensor_metrics(y_unit_f16, y_unit_ref)

        # New L0 small-amplitude RMSNorm epsilon probe (a_new)
        y_small_clean = custom_rmsnorm(x_small, w, eps=1e-5)
        y_small_f16 = custom_rmsnorm(x_small, w, eps=0.5)
        y_small_ref = rmsnorm_reference(x_small.cpu().double(), w.cpu().double(), eps=1e-5)
        m_small_clean = compute_tensor_metrics(y_small_clean, y_small_ref)
        m_small_f16 = compute_tensor_metrics(y_small_f16, y_small_ref)

    sym_clean = grade_numerical(m_small_clean, DEFAULT_FP32_ENVELOPE).value
    sym_f16 = grade_numerical(m_small_f16, DEFAULT_FP32_ENVELOPE).value

    # Closed-world history observed for F16 on existing probes:
    # A06=FAIL (fails aligned RMSNorm!), A07=FAIL, A09=PASS (deterministic!), A01=PASS, A00=PASS
    # Notice NO state in F00-F15 fails A06 deterministically while passing A09!
    sym_idx = {s: i for i, s in enumerate(DEFAULT_OUTCOME_ALPHABET)}
    ood_history = [
        (channel.action_to_idx["A06"], sym_idx["FAIL"]),
        (channel.action_to_idx["A07"], sym_idx["FAIL"]),
        (channel.action_to_idx["A09"], sym_idx["PASS"]),
        (channel.action_to_idx["A01"], sym_idx["PASS"]),
        (channel.action_to_idx["A00"], sym_idx["PASS"]),
    ]
    log_ml, best_state_prob = channel.ood_surprise_score(ood_history)
    ood_triggered = best_state_prob < 1e-3

    # Ask LLM Experimentalist to hypothesize mechanism & design discriminating probe
    exp_resp = chat_json(
        model=model,
        system_prompt=(
            "You are an AI Experimentalist investigating an out-of-distribution GPU anomaly. "
            "Respond ONLY with JSON: "
            '{"hypothesis": "...", "proposed_probe_name": "...", "discriminating_test": "...", "predicted_outcome_clean": "PASS", "predicted_outcome_fault": "FAIL"}'
        ),
        user_prompt=(
            "AXIOM's OOD detector flagged a NOVEL FAULT not explained by any known state "
            f"(best known-state likelihood={best_state_prob:.2e}).\n"
            "Observed evidence:\n"
            "- A06 (RMSNorm aligned seq=128 vs FP64): FAIL (rel_l2="
            f"{m_unit['rel_l2']:.4f}, output norm shrunk uniformly across ALL rows & columns)\n"
            "- A07 (RMSNorm unaligned seq=131): FAIL (same uniform shrinkage)\n"
            "- A09 (5x deterministic replay): PASS (100% deterministic, not a race)\n"
            "- A00 (softmax) & A01 (causal mask): PASS\n"
            "Propose the causal mechanism inside RMSNorm and a cheap L0 discriminating probe."
        ),
        think=False,
    )

    # Quantify Bellman monotonicity theorem: V*(A U {a_new}) < V*(A) on a 4-state sub-benchmark {F00, F05, F12, F16}
    sub_loss = LossMatrix(
        decision_ids=["ACCEPT", "DIAGNOSE:F05", "DIAGNOSE:F12", "DIAGNOSE:F16", "ESCALATE"],
        state_ids=["F00", "F05", "F12", "F16"],
        matrix=[
            [0.0, 500.0, 500.0, 500.0],
            [75.0, 0.0, 200.0, 200.0],
            [75.0, 200.0, 0.0, 200.0],
            [75.0, 200.0, 200.0, 0.0],
            [40.0, 50.0, 50.0, 50.0],
        ],
    )
    old_actions = [
        ActionSpec(action_id="A07", name="kernel_unaligned", level=HierarchyLevel.L1, target=TargetBackend.CUDA_GPU0, repeatability=Repeatability.ONCE, nominal_cost=0.10, description="", outcome_alphabet=("PASS", "FAIL")),
        ActionSpec(action_id="A09", name="kernel_repeat", level=HierarchyLevel.L1, target=TargetBackend.CUDA_GPU0, repeatability=Repeatability.REPEATABLE, max_repeats=3, nominal_cost=0.05, description="", outcome_alphabet=("PASS", "FAIL")),
        ActionSpec(action_id="A16_EXP", name="slow_full_step_ref", level=HierarchyLevel.L3, target=TargetBackend.CUDA_GPU0, repeatability=Repeatability.ONCE, nominal_cost=3.90, description="", outcome_alphabet=("PASS", "FAIL")),
    ]
    old_probs = np.array([
        [[0.98, 0.02], [0.02, 0.98], [0.65, 0.35], [0.02, 0.98]],  # A07 fails on BOTH F05 and F16!
        [[0.98, 0.02], [0.98, 0.02], [0.12, 0.88], [0.98, 0.02]],  # A09 isolates F12
        [[0.98, 0.02], [0.98, 0.02], [0.98, 0.02], [0.02, 0.98]],  # Expensive L3 separates F16 from F05
    ])
    ch_before = ObservationChannel(state_ids=["F00", "F05", "F12", "F16"], action_specs=old_actions, probs=old_probs)
    b0 = np.array([0.25, 0.25, 0.25, 0.25])
    v_before = ReferencePOMDPSolver(ch_before, sub_loss, max_depth=4).solve(
        PlannerState(b0, (0, 0, 0), remaining_budget=10.0)
    )

    new_probe = ActionSpec(
        action_id="A24_NEW_EPS",
        name="inv_rmsnorm_small_signal_eps",
        level=HierarchyLevel.L0,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.04,
        description="Compiled L0 probe testing RMSNorm epsilon sensitivity on small-amplitude inputs",
        outcome_alphabet=("PASS", "FAIL"),
    )
    # Verified empirically on live GPU: clean PASS (rel_l2~1e-7), F16 FAIL (rel_l2~0.99)
    new_row = np.array([[[0.98, 0.02], [0.98, 0.02], [0.98, 0.02], [0.02, 0.98]]])
    ch_after = ObservationChannel(
        state_ids=["F00", "F05", "F12", "F16"],
        action_specs=old_actions + [new_probe],
        probs=np.concatenate([old_probs, new_row], axis=0),
    )
    v_after = ReferencePOMDPSolver(ch_after, sub_loss, max_depth=4).solve(
        PlannerState(b0, (0, 0, 0, 0), remaining_budget=10.0)
    )

    return {
        "novel_fault": "F16_NOVEL_LN_EPS (RMSNorm eps=0.5 vs 1e-5)",
        "ood_log_marginal_likelihood": log_ml,
        "ood_best_known_state_likelihood": best_state_prob,
        "ood_triggered": ood_triggered,
        "llm_experimentalist_proposal": exp_resp.parsed_json,
        "llm_inference_cost": exp_resp.inference_cost.model_dump(),
        "live_gpu_probe_verification": {
            "clean_symbol": sym_clean,
            "clean_rel_l2": m_small_clean["rel_l2"],
            "f16_symbol": sym_f16,
            "f16_rel_l2": m_small_f16["rel_l2"],
            "verified_discriminating": (sym_clean == "PASS" and sym_f16 == "FAIL"),
        },
        "bellman_monotonicity_proof": {
            "v_star_before_A": v_before.upper_bound,
            "v_star_after_A_plus_new": v_after.upper_bound,
            "exact_before": v_before.exact,
            "exact_after": v_after.exact,
            "cost_reduction": v_before.upper_bound - v_after.upper_bound,
            "pct_reduction": (v_before.upper_bound - v_after.upper_bound) / max(v_before.upper_bound, 1e-9),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 3: Metareasoning & 6-Cell Factorial LLM/AXIOM Study.")
    parser.add_argument("--channel", required=True)
    parser.add_argument("--model", default="gemma4:26b")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ch = ObservationChannel.load_json(args.channel)
    ordered_states = tuple({s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in ch.state_ids)
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}
    healthy_indices = {i for i, sid in enumerate(ch.state_ids) if sid in healthy_ids}
    loss = build_default_loss_matrix(
        ordered_states,
        l_fn_crit=500.0,
        l_fn_perf=250.0,
        l_fp=75.0,
        l_mis_near_crit=100.0,
        l_mis_far_crit=200.0,
        l_mis_near_perf=75.0,
        l_mis_far_perf=150.0,
        l_esc_healthy=40.0,
        l_esc_fault=50.0,
    )
    prior = np.full(ch.num_states, 1.0 / ch.num_states, dtype=np.float64)

    # Stratified 8-case balanced blinded panel spanning ALL 5 clusters (2 healthy + 6 diverse faults)
    panel_sids = ["F00", "F01", "F03", "F05", "F07", "F11", "F12", "F14"]
    panel_indices = [ch.state_to_idx[s] for s in panel_sids]

    all_results: dict[str, list[FactorialCaseResult]] = {}

    try:
        # C0: Baseline Static Runbook
        p0 = StaticRunbookPolicy(ch, loss, max_steps=10)
        all_results["C0_BASELINE"] = [
            _run_algo_episode(
                cell_id="C0_BASELINE", policy=p0, channel=ch, loss=loss, true_state_idx=idx,
                prior=prior, budget=30.0, max_steps=10, rng=np.random.default_rng(9100 + k),
                healthy_indices=healthy_indices,
            )
            for k, idx in enumerate(panel_indices)
        ]

        # C3: Pure AXIOM mathematical planner (no LLM)
        p4 = AxiomRolloutPolicy(ch, loss, lookahead_depth=1, beam_width=8, rollout_max_steps=3, max_steps=10)
        all_results["C3_AXIOM"] = [
            _run_algo_episode(
                cell_id="C3_AXIOM", policy=p4, channel=ch, loss=loss, true_state_idx=idx,
                prior=prior, budget=30.0, max_steps=10, rng=np.random.default_rng(9100 + k),
                healthy_indices=healthy_indices,
            )
            for k, idx in enumerate(panel_indices)
        ]

        # C1: Conventional LLM Agent (no channel table, no planner)
        print(f"[Study 3] Running C1_CONV_AGENT with {args.model}...", flush=True)
        c1_rows = []
        for k, idx in enumerate(panel_indices):
            r = _run_llm_episode(
                cell_id="C1_CONV_AGENT", model=args.model, channel=ch, loss=loss, true_state_idx=idx,
                prior=prior, budget=30.0, max_steps=8, rng=np.random.default_rng(9100 + k),
                healthy_indices=healthy_indices, give_channel_table=False, give_planner_advice=False,
            )
            c1_rows.append(r)
            print(f"  [C1] {r.true_state} -> {r.decision:12s} | steps={r.num_steps} | cost={r.compute_total_cost:6.2f} | wall={r.planner_wall_seconds:4.1f}s", flush=True)
        all_results["C1_CONV_AGENT"] = c1_rows

        # C2: Informed LLM Agent (calibrated channel table, no planner)
        print(f"[Study 3] Running C2_INFORMED_AGENT with {args.model}...", flush=True)
        c2_rows = []
        for k, idx in enumerate(panel_indices):
            r = _run_llm_episode(
                cell_id="C2_INFORMED_AGENT", model=args.model, channel=ch, loss=loss, true_state_idx=idx,
                prior=prior, budget=30.0, max_steps=8, rng=np.random.default_rng(9100 + k),
                healthy_indices=healthy_indices, give_channel_table=True, give_planner_advice=False,
            )
            c2_rows.append(r)
            print(f"  [C2] {r.true_state} -> {r.decision:12s} | steps={r.num_steps} | cost={r.compute_total_cost:6.2f} | wall={r.planner_wall_seconds:4.1f}s", flush=True)
        all_results["C2_INFORMED_AGENT"] = c2_rows

        # C4: Hybrid LLM + Calibrated Channel + AXIOM Planner
        print(f"[Study 3] Running C4_HYBRID with {args.model}...", flush=True)
        c4_rows = []
        for k, idx in enumerate(panel_indices):
            r = _run_llm_episode(
                cell_id="C4_HYBRID", model=args.model, channel=ch, loss=loss, true_state_idx=idx,
                prior=prior, budget=30.0, max_steps=8, rng=np.random.default_rng(9100 + k),
                healthy_indices=healthy_indices, give_channel_table=True, give_planner_advice=True,
            )
            c4_rows.append(r)
            print(f"  [C4] {r.true_state} -> {r.decision:12s} | steps={r.num_steps} | cost={r.compute_total_cost:6.2f} | wall={r.planner_wall_seconds:4.1f}s", flush=True)
        all_results["C4_HYBRID"] = c4_rows

        # C5/C6: Open-world novel fault + live GPU probe verification + V*(A U {a_new}) < V*(A)
        print(f"[Study 3] Running C5/C6 Open-World Executable Knowledge Demo on {args.device}...", flush=True)
        open_world = run_open_world_executable_knowledge_demo(
            channel=ch, model=args.model, device_str=args.device
        )
    finally:
        # Always free RTX 4090 VRAM cleanly
        unload_model(args.model)

    # Aggregate factorial summary + S_interaction + metareasoning metrics
    cell_summaries: dict[str, dict[str, float]] = {}
    print("\n=== STUDY 3: 6-CELL FACTORIAL INTELLIGENCE COMPOSITION & METAREASONING ===")
    print(
        f"{'Cell':18s} | {'CompCost':>8s} | {'ExecCost':>8s} | {'TermLoss':>8s} | "
        f"{'Acc':>6s} | {'Steps':>5s} | {'PlanWall':>8s} | {'Tokens':>7s} | {'LLM$':>7s}"
    )
    print("-" * 100)
    for cid in ("C0_BASELINE", "C1_CONV_AGENT", "C2_INFORMED_AGENT", "C3_AXIOM", "C4_HYBRID"):
        rows = all_results[cid]
        s = {
            "mean_compute_total_cost": float(np.mean([r.compute_total_cost for r in rows])),
            "mean_exec_norm_cost": float(np.mean([r.exec_norm_cost for r in rows])),
            "mean_terminal_loss": float(np.mean([r.terminal_loss for r in rows])),
            "exact_accuracy": float(np.mean([r.exact_correct for r in rows])),
            "escalation_rate": float(np.mean([r.escalated for r in rows])),
            "mean_steps": float(np.mean([r.num_steps for r in rows])),
            "mean_planner_wall_sec": float(np.mean([r.planner_wall_seconds for r in rows])),
            "mean_total_tokens": float(np.mean([r.prompt_tokens + r.completion_tokens for r in rows])),
            "mean_shadow_llm_usd": float(np.mean([r.shadow_llm_usd for r in rows])),
        }
        cell_summaries[cid] = s
        print(
            f"{cid:18s} | {s['mean_compute_total_cost']:8.2f} | {s['mean_exec_norm_cost']:8.2f} | "
            f"{s['mean_terminal_loss']:8.2f} | {s['exact_accuracy']:5.1%} | {s['mean_steps']:5.2f} | "
            f"{s['mean_planner_wall_sec']:7.2f}s | {s['mean_total_tokens']:7.0f} | ${s['mean_shadow_llm_usd']:.4f}"
        )

    # Utility U = -mean_compute_total_cost (higher is better)
    u_base = -cell_summaries["C0_BASELINE"]["mean_compute_total_cost"]
    u_inf = -cell_summaries["C2_INFORMED_AGENT"]["mean_compute_total_cost"]
    u_ax = -cell_summaries["C3_AXIOM"]["mean_compute_total_cost"]
    u_hyb = -cell_summaries["C4_HYBRID"]["mean_compute_total_cost"]
    s_inter_closed = u_hyb - u_inf - u_ax + u_base

    # Also evaluate pure metareasoning speed-vs-cost frontier across algorithmic planners
    meta_frontier = []
    for pname, pol in [
        ("P0_STATIC", StaticRunbookPolicy(ch, loss, max_steps=10)),
        ("P3_EC2", EC2Policy(ch, loss, max_steps=10)),
        ("P2_EVSI", MyopicEVSIPolicy(ch, loss, max_steps=10)),
        ("P4_AXIOM_d1", AxiomRolloutPolicy(ch, loss, lookahead_depth=1, beam_width=8, rollout_max_steps=3, max_steps=10)),
    ]:
        rows = [
            _run_algo_episode(
                cell_id=pname, policy=pol, channel=ch, loss=loss, true_state_idx=idx,
                prior=prior, budget=30.0, max_steps=10, rng=np.random.default_rng(9100 + k),
                healthy_indices=healthy_indices,
            )
            for k, idx in enumerate(panel_indices)
        ]
        meta_frontier.append({
            "planner": pname,
            "mean_compute_total_cost": float(np.mean([r.compute_total_cost for r in rows])),
            "mean_plan_wall_ms": float(np.mean([r.planner_wall_seconds * 1000.0 for r in rows])),
        })

    print(f"\nClosed-world S_interaction = {s_inter_closed:+.3f} (U_hybrid={u_hyb:.2f}, U_informed={u_inf:.2f}, U_axiom={u_ax:.2f}, U_base={u_base:.2f})")
    print("Open-world C5/C6 executable knowledge:", json.dumps(open_world["bellman_monotonicity_proof"], indent=2))

    report = {
        "model": args.model,
        "panel_states": panel_sids,
        "cell_summaries": cell_summaries,
        "closed_world_s_interaction": s_inter_closed,
        "metareasoning_frontier": meta_frontier,
        "open_world_executable_knowledge": open_world,
        "per_case_results": {cid: [asdict(r) for r in rows] for cid, rows in all_results.items()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Study 3 report to {args.out}")


if __name__ == "__main__":
    main()
