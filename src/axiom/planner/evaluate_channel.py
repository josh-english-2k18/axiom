"""Evaluate competing investigative policies (P0-P5) against a calibrated channel JSON."""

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired policy comparison on a calibrated channel.")
    parser.add_argument("--channel", required=True, help="Path to calibrated channel JSON")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--budget", type=float, default=15.0)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--opt-depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--out", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    ch = ObservationChannel.load_json(args.channel)
    active_states = tuple(s for s in BENCHMARK_STATES if s.state_id in set(ch.state_ids))
    # Preserve channel state order
    state_map = {s.state_id: s for s in active_states}
    ordered_states = tuple(state_map[sid] for sid in ch.state_ids)
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}

    loss = build_default_loss_matrix(ordered_states)
    prior = np.full(ch.num_states, 1.0 / ch.num_states, dtype=np.float64)

    diag = ch.diagnostics(healthy_state_ids=healthy_ids)
    print(
        f"Channel: {ch.num_states} states x {ch.num_actions} actions | "
        f"min pairwise Chernoff={diag.min_pairwise_chernoff:.4f} | "
        f"unidentifiable={len(diag.unidentifiable_pairs)} | "
        f"dominated_actions={len(diag.dominated_actions)}"
    )

    s0 = PlannerState(
        belief=prior,
        action_counts=tuple(0 for _ in range(ch.num_actions)),
        remaining_budget=args.budget,
    )
    opt_solver = ReferencePOMDPSolver(ch, loss, max_depth=args.opt_depth, max_nodes=80_000)
    opt_res = opt_solver.solve(s0)
    print(
        f"Reference POMDP Bounds (depth={args.opt_depth}): "
        f"V_LB={opt_res.lower_bound:.4f}, V_UB={opt_res.upper_bound:.4f}, "
        f"gap={opt_res.gap:.4f}, exact={opt_res.exact}, nodes={opt_res.nodes_expanded}"
    )

    policies = [
        StaticRunbookPolicy(ch, loss, max_steps=args.max_steps),
        GreedyIGCostPolicy(ch, loss, max_steps=args.max_steps),
        MyopicEVSIPolicy(ch, loss, max_steps=args.max_steps),
        EC2Policy(ch, loss, max_steps=args.max_steps),
        AxiomRolloutPolicy(ch, loss, lookahead_depth=2, beam_width=8, max_steps=args.max_steps),
    ]
    summaries = paired_policy_comparison(
        channel=ch,
        loss_matrix=loss,
        policies=policies,
        prior=prior,
        budget=args.budget,
        num_episodes=args.episodes,
        seed=args.seed,
        healthy_state_ids=healthy_ids,
        max_steps=args.max_steps,
    )

    print(
        f"\n{'Policy':18s} | {'TotalCost':>10s} | {'95% CI':>17s} | "
        f"{'ExecCost':>8s} | {'TermLoss':>8s} | {'Steps':>5s} | {'Acc':>6s} | {'Esc':>5s} | {'FP':>5s} | {'FN':>5s}"
    )
    print("-" * 108)
    for pid, s in summaries.items():
        print(
            f"{pid:18s} | {s.mean_total_cost:10.3f} | "
            f"[{s.ci95_total_cost[0]:6.3f}, {s.ci95_total_cost[1]:6.3f}] | "
            f"{s.mean_execution_cost:8.3f} | {s.mean_terminal_loss:8.3f} | "
            f"{s.mean_steps:5.2f} | {s.exact_accuracy:5.1%} | {s.escalation_rate:5.1%} | "
            f"{s.false_positive_rate:5.1%} | {s.false_negative_rate:5.1%}"
        )

    if args.out:
        report = {
            "diagnostics": diag.model_dump(),
            "reference_bounds": {
                "depth": args.opt_depth,
                "lower_bound": opt_res.lower_bound,
                "upper_bound": opt_res.upper_bound,
                "gap": opt_res.gap,
                "exact": opt_res.exact,
                "nodes_expanded": opt_res.nodes_expanded,
            },
            "summaries": {pid: s.__dict__ for pid, s in summaries.items()},
        }
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
