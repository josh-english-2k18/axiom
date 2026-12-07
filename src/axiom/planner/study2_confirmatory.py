"""Study 2: Empirical test of the Square-Root Calibration Allocation Law & Confirmatory Campaign 2.

Part A (Offline controlled comparison against true channel):
  Compares 4 calibration allocation/estimation strategies across 4 compute budgets B:
    1. Uniform + Jeffreys
    2. Sqrt-Per-Action (Symmetric across states) + Jeffreys
    3. Sqrt-Per-Cell (Naive non-uniform) + Jeffreys  [tests smoothing-asymmetry trap]
    4. Sqrt-Per-Cell + Empirical-Bayes               [tests symmetry-preserving fix]

Part B (Escalation-cost L_esc phase-transition curve & Confirmatory Campaign 2):
  Sweeps loss_scale in {0.5, 1.0, 2.5, 5.0, 10.0} on the frozen confirmatory channel
  calibrated on disjoint seeds (1500+) and evaluated on strictly held-out seeds (3500+).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from axiom.core.benchmark import BENCHMARK_STATES, build_default_loss_matrix
from axiom.planner.adaptive_cal import (
    compute_action_importance_weights,
    fit_channel_empirical_bayes,
    solve_sqrt_allocation,
)
from axiom.planner.analyze_campaign import prune_dominated_actions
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


def run_allocation_law_benchmark(
    reference_channel: ObservationChannel,
    *,
    budgets: tuple[float, ...] = (150.0, 300.0, 600.0, 1200.0),
    trials: int = 12,
    seed: int = 6000,
) -> list[dict[str, object]]:
    """Empirically compare Uniform vs Square-Root calibration strategies at matched compute budgets."""
    ordered_states = tuple(
        {s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in reference_channel.state_ids
    )
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}
    healthy_indices = [i for i, s in enumerate(ordered_states) if s.is_healthy]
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
    prior = np.full(reference_channel.num_states, 1.0 / reference_channel.num_states)

    # Importance weights w_a and unit costs (cost of running 1 rep across all 16 states = 16 * c(a))
    w_a = compute_action_importance_weights(reference_channel, loss, healthy_state_ids=healthy_ids)
    c_a_all_states = np.array([s.nominal_cost * reference_channel.num_states for s in reference_channel.action_specs])
    action_ids = [s.action_id for s in reference_channel.action_specs]

    # Cell-level weights (M*K cells) for testing naive vs EB non-uniform cell allocation
    cell_ids: list[str] = []
    cell_w: list[float] = []
    cell_c: list[float] = []
    for a_idx, spec in enumerate(reference_channel.action_specs):
        for f_idx, sid in enumerate(reference_channel.state_ids):
            cell_ids.append(f"{spec.action_id}:{sid}")
            # Weight fault cells higher by L_FN than healthy cells -> creates non-uniform n_{f,a}
            sev_mult = 3.0 if sid not in healthy_ids else 1.0
            cell_w.append(float(w_a[a_idx]) * sev_mult)
            cell_c.append(spec.nominal_cost)
    cell_w_arr = np.array(cell_w)
    cell_c_arr = np.array(cell_c)

    rng = np.random.default_rng(seed)
    results: list[dict[str, object]] = []

    for budget in budgets:
        # 1. Uniform reps per action
        n_unif = max(2, int(budget // float(c_a_all_states.sum())))
        unif_counts_plan = [n_unif] * reference_channel.num_actions

        # 2. Sqrt-Per-Action (symmetric across states within each action)
        alloc_act = solve_sqrt_allocation(
            item_ids=action_ids,
            weights=w_a,
            unit_costs=c_a_all_states,
            budget=budget,
            kappa=2.0,
            n_min=2,
            n_max=200,
        )

        # 3. Sqrt-Per-Cell (non-uniform across states within an action)
        alloc_cell = solve_sqrt_allocation(
            item_ids=cell_ids,
            weights=cell_w_arr,
            unit_costs=cell_c_arr,
            budget=budget,
            kappa=2.0,
            n_min=2,
            n_max=200,
        )
        cell_n_mat = np.array(alloc_cell.counts, dtype=np.int64).reshape(
            reference_channel.num_actions, reference_channel.num_states
        )

        def eval_strategy(
            name: str, n_matrix: np.ndarray, use_eb: bool, b_val: float = budget
        ) -> dict[str, float]:
            total_costs = []
            accept_rates = []
            spurious_healthy_cs = []
            for t in range(trials):
                # Sample empirical calibration counts from reference_channel
                K, M, O = reference_channel.probs.shape
                emp_counts = np.zeros((K, M, O), dtype=np.float64)
                for a_i, spec in enumerate(reference_channel.action_specs):
                    k_y = len(spec.outcome_alphabet)
                    for f_i in range(M):
                        n_rep = int(n_matrix[a_i, f_i])
                        p_true = reference_channel.probs[a_i, f_i, :k_y]
                        emp_counts[a_i, f_i, :k_y] = rng.multinomial(n_rep, p_true)

                if use_eb:
                    est_ch = fit_channel_empirical_bayes(
                        state_ids=reference_channel.state_ids,
                        action_specs=reference_channel.action_specs,
                        counts=emp_counts,
                        alpha=0.5,
                    )
                else:
                    est_ch = ObservationChannel.from_counts(
                        state_ids=reference_channel.state_ids,
                        action_specs=reference_channel.action_specs,
                        counts=emp_counts,
                        alpha=0.5,
                    )

                # Measure spurious healthy-vs-healthy Chernoff divergence on A01 (where all healthy are 100% PASS)
                c_h = est_ch.chernoff_information(
                    est_ch.probs[1, healthy_indices[0]], est_ch.probs[1, healthy_indices[2]]
                )
                spurious_healthy_cs.append(c_h)

                # Evaluate EC2 policy planned on est_ch against true reference_channel
                pol = EC2Policy(est_ch, loss, max_steps=12)
                summary = paired_policy_comparison(
                    channel=reference_channel,
                    loss_matrix=loss,
                    policies=[pol],
                    prior=prior,
                    budget=30.0,
                    num_episodes=80,
                    seed=7000 + t * 50,
                    healthy_state_ids=healthy_ids,
                    max_steps=12,
                )[pol.policy_id]
                total_costs.append(summary.mean_total_cost)
                accept_rates.append(1.0 - summary.escalation_rate - summary.false_positive_rate)

            return {
                "strategy": name,
                "budget": b_val,
                "actual_cal_cost": float(
                    np.sum(
                        n_matrix
                        * np.array([s.nominal_cost for s in reference_channel.action_specs])[:, None]
                    )
                ),
                "mean_downstream_total_cost": float(np.mean(total_costs)),
                "std_downstream_total_cost": float(np.std(total_costs)),
                "mean_spurious_healthy_chernoff": float(np.mean(spurious_healthy_cs)),
                "mean_resolution_rate": float(np.mean(accept_rates)),
            }

        unif_mat = np.tile(np.array(unif_counts_plan)[:, None], (1, reference_channel.num_states))
        act_mat = np.tile(np.array(alloc_act.counts)[:, None], (1, reference_channel.num_states))

        row_unif = eval_strategy("Uniform_Jeffreys", unif_mat, use_eb=False)
        row_act = eval_strategy("Sqrt_PerAction_Sym", act_mat, use_eb=False)
        row_cell_naive = eval_strategy("Sqrt_PerCell_Naive", cell_n_mat, use_eb=False)
        row_cell_eb = eval_strategy("Sqrt_PerCell_EmpBayes", cell_n_mat, use_eb=True)
        results.extend([row_unif, row_act, row_cell_naive, row_cell_eb])

    return results


def run_escalation_phase_transition(
    channel: ObservationChannel,
    *,
    loss_scales: tuple[float, ...] = (0.5, 1.0, 2.5, 5.0, 10.0),
    episodes: int = 300,
    seed: int = 8000,
) -> list[dict[str, object]]:
    """Measure the exact phase transition from Escalate-after-L2 -> Full L3/L4 resolution vs L_esc."""
    ordered_states = tuple(
        {s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in channel.state_ids
    )
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}
    prior = np.full(channel.num_states, 1.0 / channel.num_states)
    diag = channel.diagnostics(healthy_state_ids=healthy_ids)
    dom_ids = {a_p for a_p, _ in diag.dominated_actions}
    pruned = prune_dominated_actions(channel, dom_ids)

    curve: list[dict[str, object]] = []
    for scale in loss_scales:
        loss = build_default_loss_matrix(
            ordered_states,
            l_fn_crit=100.0 * scale,
            l_fn_perf=50.0 * scale,
            l_fp=15.0 * scale,
            l_mis_near_crit=20.0 * scale,
            l_mis_far_crit=40.0 * scale,
            l_mis_near_perf=15.0 * scale,
            l_mis_far_perf=30.0 * scale,
            l_esc_healthy=8.0 * scale,
            l_esc_fault=10.0 * scale,
        )
        s0_p = PlannerState(belief=prior, action_counts=(0,) * pruned.num_actions, remaining_budget=30.0)
        opt_res = ReferencePOMDPSolver(pruned, loss, max_depth=3, max_nodes=12_000).solve(s0_p)

        policies = [
            StaticRunbookPolicy(channel, loss, max_steps=12),
            GreedyIGCostPolicy(channel, loss, max_steps=12),
            MyopicEVSIPolicy(channel, loss, max_steps=12),
            EC2Policy(channel, loss, max_steps=12),
            AxiomRolloutPolicy(
                channel, loss, lookahead_depth=1, beam_width=8, rollout_max_steps=3, max_steps=12
            ),
        ]
        summaries = paired_policy_comparison(
            channel=channel,
            loss_matrix=loss,
            policies=policies,
            prior=prior,
            budget=30.0,
            num_episodes=episodes,
            seed=seed,
            healthy_state_ids=healthy_ids,
            max_steps=12,
        )
        curve.append(
            {
                "loss_scale": scale,
                "l_esc_fault": 10.0 * scale,
                "l_fn_crit": 100.0 * scale,
                "v_star_h3_exact": opt_res.exact,
                "v_star_h3_lb": opt_res.lower_bound,
                "v_star_h3_ub": opt_res.upper_bound,
                "summaries": {pid: asdict(s) for pid, s in summaries.items()},
            }
        )
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 2: Adaptive Calibration Law & Confirmatory Campaign 2.")
    parser.add_argument("--channel", required=True, help="Calibrated heterogeneous channel JSON")
    parser.add_argument("--out", required=True, help="Output JSON report path")
    parser.add_argument("--episodes", type=int, default=300)
    args = parser.parse_args()

    ch = ObservationChannel.load_json(args.channel)
    ordered_states = tuple({s.state_id: s for s in BENCHMARK_STATES}[sid] for sid in ch.state_ids)
    healthy_ids = {s.state_id for s in ordered_states if s.is_healthy}
    loss_prod = build_default_loss_matrix(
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

    # Print the exact square-root allocation plan for a 600-unit calibration budget
    w_a = compute_action_importance_weights(ch, loss_prod, healthy_state_ids=healthy_ids)
    c_a = np.array([s.nominal_cost * ch.num_states for s in ch.action_specs])
    plan = solve_sqrt_allocation(
        item_ids=[s.action_id for s in ch.action_specs],
        weights=w_a,
        unit_costs=c_a,
        budget=600.0,
        kappa=2.0,
        n_min=3,
        n_max=80,
    )
    print("=== SQUARE-ROOT CALIBRATION ALLOCATION PLAN (B=600 units) ===", flush=True)
    for aid, n_i, w_i, c_i in zip(plan.item_ids, plan.counts, plan.weights, plan.unit_costs, strict=True):
        print(f"  {aid} | n*={n_i:2d} reps/state | w={w_i:7.1f} | cost/rep(16 states)={c_i:6.2f}")

    print("\n=== PART A: ALLOCATION STRATEGY BENCHMARK ===", flush=True)
    alloc_bench = run_allocation_law_benchmark(ch)
    for row in alloc_bench:
        print(
            f"  B={row['budget']:6.0f} | {row['strategy']:22s} | "
            f"downstream_cost={row['mean_downstream_total_cost']:6.2f} +/- {row['std_downstream_total_cost']:4.2f} | "
            f"spurious_C={row['mean_spurious_healthy_chernoff']:.5f}"
        )

    print("\n=== PART B: ESCALATION PHASE-TRANSITION CURVE (EXACT V*(H=3) + P0-P4) ===", flush=True)
    phase_curve = run_escalation_phase_transition(ch, episodes=args.episodes)
    for pt in phase_curve:
        p4 = pt["summaries"]["P4_AXIOM_ROLLOUT"]
        p1 = pt["summaries"]["P1_GREEDY_IG"]
        p0 = pt["summaries"]["P0_STATIC"]
        print(
            f"  L_esc={pt['l_esc_fault']:5.1f} | V*(H=3)=[{pt['v_star_h3_lb']:6.2f}, {pt['v_star_h3_ub']:6.2f}] "
            f"(exact={pt['v_star_h3_exact']}) | "
            f"P0={p0['mean_total_cost']:6.2f} | P1_IG={p1['mean_total_cost']:6.2f} | "
            f"P4={p4['mean_total_cost']:6.2f} (exec={p4['mean_execution_cost']:5.2f}, "
            f"acc={p4['exact_accuracy']:5.1%}, esc={p4['escalation_rate']:5.1%})"
        )

    payload = {
        "channel_source": args.channel,
        "sqrt_plan_b600": asdict(plan),
        "allocation_benchmark": alloc_bench,
        "escalation_phase_transition": phase_curve,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Study 2 report to {args.out}")


if __name__ == "__main__":
    main()
