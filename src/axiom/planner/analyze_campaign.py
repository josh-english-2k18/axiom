"""Merge heterogeneous MacBook MPS + Linux 2x4090 channels and run Campaign 1 analysis vs V*."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from axiom.core.benchmark import BENCHMARK_STATES, build_default_loss_matrix
from axiom.planner.channel import ObservationChannel
from axiom.planner.policies import (
    AxiomRolloutPolicy,
    EC2Policy,
    GreedyIGCostPolicy,
    MyopicEVSIPolicy,
    PlannerState,
    StaticRunbookPolicy,
)
from axiom.planner.simulator import paired_policy_comparison
from axiom.planner.solver import ReferencePOMDPSolver


def merge_heterogeneous_channels(
    cuda_channel: ObservationChannel,
    mps_channel: ObservationChannel,
    *,
    mps_action_ids: tuple[str, ...] = ("A04", "A05"),
) -> ObservationChannel:
    """Replace specified cross-backend actions in the CUDA channel with real MacBook MPS rows."""
    probs = cuda_channel.probs.copy()
    counts = None if cuda_channel.counts is None else cuda_channel.counts.copy()
    specs = list(cuda_channel.action_specs)
    meta = json.loads(json.dumps(cuda_channel.metadata))
    cost_stats = meta.setdefault("cost_stats", {})
    mps_cost_stats = mps_channel.metadata.get("cost_stats", {})

    for aid in mps_action_ids:
        if aid not in cuda_channel.action_to_idx or aid not in mps_channel.action_to_idx:
            continue
        c_idx = cuda_channel.action_to_idx[aid]
        m_idx = mps_channel.action_to_idx[aid]
        probs[c_idx] = mps_channel.probs[m_idx]
        if counts is not None and mps_channel.counts is not None:
            counts[c_idx] = mps_channel.counts[m_idx]
        if aid in mps_cost_stats:
            cost_stats[aid] = {**mps_cost_stats[aid], "host": "macbook_m4_max_mps"}

    # Re-normalize planning nominal_cost smoothly from unified shadow USD (log-compressed or direct ratio)
    # Use direct physical shadow-USD ratio anchored so median L0 op = 0.05 units (keeping 100x L0->L4 span
    # proportional to real measured compute cost without extreme millisecond timer noise).
    shadows = [max(float(cost_stats[s.action_id]["mean_shadow_usd"]), 1e-9) for s in specs]
    l0_shadows = [
        max(float(cost_stats[s.action_id]["mean_shadow_usd"]), 1e-9)
        for s in specs
        if s.level.value == "L0"
    ]
    anchor = float(np.median(l0_shadows)) if l0_shadows else min(shadows)
    updated_specs = []
    for s, sh in zip(specs, shadows, strict=True):
        # Cap ratio softly only at >= 0.03 so sub-anchor fast ops stay positive
        norm_cost = round(max(0.03, 0.05 * (sh / anchor)), 4)
        updated_specs.append(s.model_copy(update={"nominal_cost": norm_cost}))

    meta["heterogeneous_merge"] = {
        "cuda_host": "lambda-vector-ai (2x RTX 4090)",
        "mps_host": "macbook (Apple M4 Max MPS)",
        "mps_replaced_actions": list(mps_action_ids),
        "cost_anchor_shadow_usd": anchor,
    }
    return ObservationChannel(
        state_ids=cuda_channel.state_ids,
        action_specs=updated_specs,
        probs=probs,
        counts=counts,
        alpha=cuda_channel.alpha,
        metadata=meta,
    )


def prune_dominated_actions(
    channel: ObservationChannel,
    dominated_ids: set[str],
) -> ObservationChannel:
    """Return a reduced channel excluding strictly cost-dominated actions (for exact V* solving)."""
    keep_idx = [i for i, s in enumerate(channel.action_specs) if s.action_id not in dominated_ids]
    keep_specs = [channel.action_specs[i] for i in keep_idx]
    keep_probs = channel.probs[keep_idx]
    keep_counts = None if channel.counts is None else channel.counts[keep_idx]
    return ObservationChannel(
        state_ids=channel.state_ids,
        action_specs=keep_specs,
        probs=keep_probs,
        counts=keep_counts,
        alpha=channel.alpha,
        metadata=channel.metadata,
    )


def run_regime(
    *,
    label: str,
    channel: ObservationChannel,
    pruned_channel: ObservationChannel,
    prior: np.ndarray,
    budget: float,
    episodes: int,
    max_steps: int,
    opt_depth: int,
    seed: int,
    loss_scale: float = 1.0,
) -> dict[str, object]:
    ordered_states = tuple(
        {s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in channel.state_ids
    )
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}
    loss = build_default_loss_matrix(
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

    # Certified reference bounds on the non-dominated action set (Blackwell/cost-undominated actions
    # preserve V* exactly while shrinking the branching factor dramatically!)
    s0_pruned = PlannerState(
        belief=prior,
        action_counts=tuple(0 for _ in range(pruned_channel.num_actions)),
        remaining_budget=budget,
    )
    opt_solver = ReferencePOMDPSolver(
        pruned_channel, loss, max_depth=opt_depth, max_nodes=8_000, policy_id=f"P5_OPT_REF(H={opt_depth})"
    )
    opt_res = opt_solver.solve(s0_pruned)

    policies = [
        StaticRunbookPolicy(channel, loss, max_steps=max_steps),
        GreedyIGCostPolicy(channel, loss, max_steps=max_steps),
        MyopicEVSIPolicy(channel, loss, max_steps=max_steps),
        EC2Policy(channel, loss, max_steps=max_steps),
        AxiomRolloutPolicy(
            channel, loss, lookahead_depth=1, beam_width=8, rollout_max_steps=3, max_steps=max_steps
        ),
    ]
    summaries = paired_policy_comparison(
        channel=channel,
        loss_matrix=loss,
        policies=policies,
        prior=prior,
        budget=budget,
        num_episodes=episodes,
        seed=seed,
        healthy_state_ids=healthy_ids,
        max_steps=max_steps,
    )

    # Evaluate P5_OPT_REF empirically using the already-populated tree cache
    opt_solver.max_nodes = 400
    opt_eval_eps = min(episodes, 100)
    opt_summaries = paired_policy_comparison(
        channel=pruned_channel,
        loss_matrix=loss,
        policies=[opt_solver],
        prior=prior,
        budget=budget,
        num_episodes=opt_eval_eps,
        seed=seed,
        healthy_state_ids=healthy_ids,
        max_steps=opt_depth,
    )
    summaries[opt_solver.policy_id] = opt_summaries[opt_solver.policy_id]

    print(f"\n==================== REGIME: {label} ====================", flush=True)
    print(
        f"Certified V* (H={opt_depth}, non-dominated |A|={pruned_channel.num_actions}): "
        f"LB={opt_res.lower_bound:.3f}, UB={opt_res.upper_bound:.3f}, "
        f"gap={opt_res.gap:.3f}, exact={opt_res.exact}, nodes={opt_res.nodes_expanded}",
        flush=True,
    )
    print(
        f"{'Policy':18s} | {'TotalCost':>9s} | {'95% CI':>17s} | "
        f"{'ExecCost':>8s} | {'TermLoss':>8s} | {'Steps':>5s} | {'Acc':>6s} | {'Esc':>5s} | {'FP':>5s} | {'FN':>5s}",
        flush=True,
    )
    print("-" * 107, flush=True)
    for pid, s in summaries.items():
        print(
            f"{pid:18s} | {s.mean_total_cost:9.3f} | "
            f"[{s.ci95_total_cost[0]:6.3f}, {s.ci95_total_cost[1]:6.3f}] | "
            f"{s.mean_execution_cost:8.3f} | {s.mean_terminal_loss:8.3f} | "
            f"{s.mean_steps:5.2f} | {s.exact_accuracy:5.1%} | {s.escalation_rate:5.1%} | "
            f"{s.false_positive_rate:5.1%} | {s.false_negative_rate:5.1%}",
            flush=True,
        )

    return {
        "label": label,
        "certified_bounds": {
            "depth": opt_depth,
            "pruned_actions": pruned_channel.num_actions,
            "lower_bound": opt_res.lower_bound,
            "upper_bound": opt_res.upper_bound,
            "gap": opt_res.gap,
            "exact": opt_res.exact,
            "nodes_expanded": opt_res.nodes_expanded,
        },
        "summaries": {pid: s.__dict__ for pid, s in summaries.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge MPS+CUDA channels and run Campaign 1 analysis.")
    parser.add_argument("--cuda-channel", required=True)
    parser.add_argument("--mps-channel", required=True)
    parser.add_argument("--merged-out", required=True)
    parser.add_argument("--report-out", required=True)
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--budget", type=float, default=18.0)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--opt-depth", type=int, default=4)
    args = parser.parse_args()

    ch_cuda = ObservationChannel.load_json(args.cuda_channel)
    ch_mps = ObservationChannel.load_json(args.mps_channel)
    ch = merge_heterogeneous_channels(ch_cuda, ch_mps)
    Path(args.merged_out).parent.mkdir(parents=True, exist_ok=True)
    ch.save_json(args.merged_out)

    ordered_states = tuple(
        {s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in ch.state_ids
    )
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}
    diag = ch.diagnostics(healthy_state_ids=healthy_ids)

    print("=== EMPIRICAL COST SPECTRUM (REAL HARDWARE) ===")
    cost_stats = ch.metadata.get("cost_stats", {})
    for spec in ch.action_specs:
        cs = cost_stats.get(spec.action_id, {})
        print(
            f"  {spec.action_id} [{spec.level.value}] {spec.name:24s} | "
            f"wall={cs.get('mean_wall_seconds', 0.0):6.3f}s | "
            f"shadow=${cs.get('mean_shadow_usd', 0.0):.6f} | "
            f"norm_cost={spec.nominal_cost:7.4f} | {spec.repeatability.value}"
        )

    print("\n=== CHANNEL IDENTIFIABILITY & DOMINANCE DIAGNOSTICS ===")
    print(f"Min pairwise Chernoff (cross-decision): {diag.min_pairwise_chernoff:.4f}")
    print(f"Unidentifiable pairs (<0.05): {diag.unidentifiable_pairs}")
    print(f"Cost-dominated actions ({len(diag.dominated_actions)}): {diag.dominated_actions}")

    dom_ids = {a_prime for a_prime, _ in diag.dominated_actions}
    pruned_ch = prune_dominated_actions(ch, dom_ids)

    # Regime 1: Tight-escalation regime (loss_scale=1.0: L_esc=8-10 vs L3/L4 costs 1-4 -> emergent escalation)
    prior_uniform = np.full(ch.num_states, 1.0 / ch.num_states, dtype=np.float64)
    r1 = run_regime(
        label="Regime 1: Uniform Prior, Tight Escalation (L_esc=8-10, 4.0 bits)",
        channel=ch,
        pruned_channel=pruned_ch,
        prior=prior_uniform,
        budget=args.budget,
        episodes=args.episodes,
        max_steps=args.max_steps,
        opt_depth=args.opt_depth,
        seed=3000,
        loss_scale=1.0,
    )

    # Regime 2: Production-scale loss regime (loss_scale=5.0: L_esc=40-50, L_FN_crit=500 -> full L0-L4 resolution)
    r2 = run_regime(
        label="Regime 2: Uniform Prior, Production Risk (L_esc=40-50, L_FN=500)",
        channel=ch,
        pruned_channel=pruned_ch,
        prior=prior_uniform,
        budget=args.budget,
        episodes=args.episodes,
        max_steps=12,
        opt_depth=args.opt_depth,
        seed=3500,
        loss_scale=5.0,
    )

    # Regime 3: Operational high-healthy prior (85% healthy / 15% fault, production risk)
    prior_ops = np.zeros(ch.num_states, dtype=np.float64)
    n_h = len(healthy_ids)
    n_f = ch.num_states - n_h
    for i, sid in enumerate(ch.state_ids):
        prior_ops[i] = (0.85 / n_h) if sid in healthy_ids else (0.15 / n_f)
    r3 = run_regime(
        label="Regime 3: Operational Prior (85% healthy / 15% fault, Production Risk)",
        channel=ch,
        pruned_channel=pruned_ch,
        prior=prior_ops,
        budget=args.budget,
        episodes=args.episodes,
        max_steps=12,
        opt_depth=args.opt_depth,
        seed=4000,
        loss_scale=5.0,
    )

    report = {
        "merged_channel": args.merged_out,
        "diagnostics": diag.model_dump(),
        "regimes": [r1, r2, r3],
    }
    Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full Campaign 1 report to {args.report_out}")


if __name__ == "__main__":
    main()
