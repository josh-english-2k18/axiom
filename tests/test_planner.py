"""Mathematical invariant and policy tests for axiom.core and axiom.planner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from axiom.core.benchmark import BENCHMARK_ACTIONS, BENCHMARK_STATES, build_default_loss_matrix
from axiom.core.models import (
    ActionSpec,
    EvidenceLedger,
    ExecutionCost,
    HierarchyLevel,
    InferenceCost,
    InvestigationStep,
    LossMatrix,
    Observation,
    Repeatability,
    TargetBackend,
)
from axiom.planner.channel import ObservationChannel
from axiom.planner.policies import (
    AxiomRolloutPolicy,
    EC2Policy,
    GreedyIGCostPolicy,
    MyopicEVSIPolicy,
    PlannerState,
    StaticRunbookPolicy,
    admissible_actions,
)
from axiom.planner.simulator import paired_policy_comparison
from axiom.planner.solver import ReferencePOMDPSolver


def test_canonical_benchmark_dimensions_and_loss_matrix() -> None:
    assert len(BENCHMARK_STATES) == 16
    assert len(BENCHMARK_ACTIONS) == 24
    healthy = [s for s in BENCHMARK_STATES if s.is_healthy]
    assert len(healthy) == 3

    L = build_default_loss_matrix()
    arr = L.as_array()
    # 1 ACCEPT + 13 DIAGNOSE + 1 ESCALATE = 15 decisions, 16 states
    assert arr.shape == (15, 16)
    # Every state has a zero-loss optimal decision
    assert np.allclose(arr.min(axis=0), 0.0)
    # Accepting a critical fault is more costly than escalating or false-positiving
    assert L.loss("ACCEPT", "F03") > L.loss("DIAGNOSE:F03", "F00") > L.loss("ESCALATE", "F00")


def test_dual_cost_accounting_stays_strictly_separated() -> None:
    exec_cost = ExecutionCost.from_measurements(
        wall_seconds=10.0, gpu_seconds=10.0, gpu_count=1, cpu_seconds=2.0
    )
    inf_cost = InferenceCost(
        planner_cpu_seconds=0.05, prompt_tokens=1500, completion_tokens=400, api_usd=0.025
    )
    obs = Observation(
        case_id="case_test",
        action_id="A00",
        symbol="PASS",
        execution_cost=exec_cost,
    )
    ledger = EvidenceLedger(
        case_id="case_test",
        policy_id="P6_LLM",
        state_ids=["F00", "F03"],
        prior=[0.5, 0.5],
        steps=[
            InvestigationStep(
                step_index=0,
                action_id="A00",
                observation=obs,
                inference_cost=inf_cost,
                belief_before=[0.5, 0.5],
                belief_after=[0.9, 0.1],
            )
        ],
    )
    assert ledger.total_execution_shadow_usd > 0.0
    assert ledger.total_inference_usd == pytest.approx(0.025)
    assert ledger.total_economic_usd == pytest.approx(
        ledger.total_execution_shadow_usd + ledger.total_inference_usd
    )


def test_channel_bayes_mi_chernoff_and_serialization(tmp_path: Path) -> None:
    actions = [
        ActionSpec(
            action_id="A0",
            name="discriminating",
            level=HierarchyLevel.L0,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.ONCE,
            nominal_cost=0.1,
            description="Separates F0 from F1",
            outcome_alphabet=("PASS", "FAIL"),
        ),
        ActionSpec(
            action_id="A1",
            name="expensive_dominated",
            level=HierarchyLevel.L3,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.ONCE,
            nominal_cost=1.0,
            description="Strictly dominated by A0",
            outcome_alphabet=("PASS", "FAIL"),
        ),
    ]
    counts = np.array(
        [
            [[95, 5], [5, 95]],   # A0: strong separator
            [[70, 30], [30, 70]], # A1: weaker AND more expensive
        ],
        dtype=np.float64,
    )
    ch = ObservationChannel.from_counts(
        state_ids=["F0", "F1"], action_specs=actions, counts=counts, alpha=0.5
    )

    b0 = np.array([0.5, 0.5])
    # Exact MI check: H(F) - E[H(F|Y)]
    mi = ch.expected_information_gain(b0, 0)
    h_before = -float(np.sum(b0 * np.log(b0)))
    h_after = 0.0
    for y in range(2):
        post, p_y = ch.bayes_update(b0, 0, y)
        assert np.isclose(post.sum(), 1.0)
        h_after += p_y * (-float(np.sum(post * np.log(post))))
    assert mi == pytest.approx(h_before - h_after, abs=1e-10)

    # Exact Chernoff for symmetric Bernoulli(p) vs Bernoulli(1-p): -log(2*sqrt(p*(1-p)))
    p = ch.probs[0, 0, 0]
    expected_c = -np.log(2.0 * np.sqrt(p * (1.0 - p)))
    assert ch.chernoff_information(ch.probs[0, 0], ch.probs[0, 1]) == pytest.approx(
        expected_c, abs=1e-6
    )

    diag = ch.diagnostics()
    assert diag.unidentifiable_pairs == []
    assert ("A1", "A0") in diag.dominated_actions

    # Roundtrip JSON serialization
    p_file = tmp_path / "channel.json"
    ch.save_json(p_file)
    ch2 = ObservationChannel.load_json(p_file)
    assert np.allclose(ch.probs, ch2.probs)


def test_emergent_escalation_and_repeatability_rules() -> None:
    loss = LossMatrix(
        decision_ids=["ACCEPT", "DIAGNOSE:F1", "DIAGNOSE:F2", "ESCALATE"],
        state_ids=["F0", "F1", "F2"],
        matrix=[
            [0.0, 100.0, 100.0],
            [15.0, 0.0, 40.0],
            [15.0, 40.0, 0.0],
            [8.0, 10.0, 10.0],
        ],
    )
    # 50/50 ambiguity between F1 and F2 -> DIAGNOSE costs 20, ACCEPT costs 100, ESCALATE costs 10!
    risk, _, decision_id = loss.terminal_risk(np.array([0.0, 0.5, 0.5]))
    assert decision_id == "ESCALATE"
    assert risk == pytest.approx(10.0)

    specs = [
        ActionSpec(
            action_id="DET",
            name="det",
            level=HierarchyLevel.L0,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.ONCE,
            nominal_cost=0.2,
            description="once",
            outcome_alphabet=("PASS", "FAIL"),
        ),
        ActionSpec(
            action_id="REP",
            name="rep",
            level=HierarchyLevel.L1,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.REPEATABLE,
            max_repeats=3,
            nominal_cost=0.2,
            description="repeatable",
            outcome_alphabet=("PASS", "FAIL"),
        ),
    ]
    s1 = PlannerState(belief=np.array([0.34, 0.33, 0.33]), action_counts=(1, 1), remaining_budget=5.0)
    assert admissible_actions(s1, specs) == [1]  # DET excluded, REP allowed
    s2 = PlannerState(belief=np.array([0.34, 0.33, 0.33]), action_counts=(1, 3), remaining_budget=5.0)
    assert admissible_actions(s2, specs) == []  # REP hit max_repeats


def test_asymmetric_loss_separates_decision_theoretic_from_greedy_ig() -> None:
    """Classic counterexample: Greedy IG wastes compute splitting two healthy states (0 decision value),
    while EC2 / AXIOM Rollout / Reference POMDP Solver ignore it and test the fault boundary directly."""
    loss = LossMatrix(
        decision_ids=["ACCEPT", "DIAGNOSE:F2", "ESCALATE"],
        state_ids=["H0", "H1", "F2"],
        matrix=[
            [0.0, 0.0, 100.0],  # ACCEPT treats H0 and H1 identically
            [20.0, 20.0, 0.0],  # DIAGNOSE:F2
            [8.0, 8.0, 10.0],   # ESCALATE
        ],
    )
    actions = [
        ActionSpec(
            action_id="A_HEALTHY_SPLIT",
            name="healthy_splitter",
            level=HierarchyLevel.L0,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.ONCE,
            nominal_cost=0.10,
            description="Cheaply separates H0 from H1, useless for F2!",
            outcome_alphabet=("PASS", "FAIL"),
        ),
        ActionSpec(
            action_id="A_FAULT_CHECK",
            name="fault_checker",
            level=HierarchyLevel.L1,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.ONCE,
            nominal_cost=0.50,
            description="Cleanly separates {H0, H1} from F2",
            outcome_alphabet=("PASS", "FAIL"),
        ),
    ]
    probs = np.array(
        [
            # A_HEALTHY_SPLIT: H0->PASS, H1->FAIL, F2->50/50 (high Shannon IG per cost, ZERO decision value!)
            [[0.99, 0.01], [0.01, 0.99], [0.50, 0.50]],
            # A_FAULT_CHECK: H0/H1->PASS, F2->FAIL
            [[0.98, 0.02], [0.98, 0.02], [0.02, 0.98]],
        ],
        dtype=np.float64,
    )
    ch = ObservationChannel(state_ids=["H0", "H1", "F2"], action_specs=actions, probs=probs)
    b0 = np.array([0.45, 0.45, 0.10])
    s0 = PlannerState(belief=b0, action_counts=(0, 0), remaining_budget=5.0)

    ig_choice = GreedyIGCostPolicy(ch, loss).select(s0)
    ec2_choice = EC2Policy(ch, loss).select(s0)
    rollout_choice = AxiomRolloutPolicy(ch, loss, lookahead_depth=2).select(s0)
    opt_res = ReferencePOMDPSolver(ch, loss, max_depth=3).solve(s0)

    # Greedy IG falls for the cheap healthy-splitter trap (index 0)
    assert ig_choice.action_idx == 0
    # Decision-theoretic policies skip the trap and go straight to A_FAULT_CHECK (index 1)
    assert ec2_choice.action_idx == 1
    assert rollout_choice.action_idx == 1
    assert opt_res.exact
    assert opt_res.optimal_action_idx == 1


def test_reference_solver_exactness_and_executable_knowledge_monotonicity() -> None:
    """Verify V_LB <= V* <= V_UB, empirical match, and Bellman monotonicity V*(A U {a_new}) < V*(A)."""
    loss = LossMatrix(
        decision_ids=["ACCEPT", "DIAGNOSE:F1", "DIAGNOSE:F2", "DIAGNOSE:F3", "ESCALATE"],
        state_ids=["H0", "F1", "F2", "F3"],
        matrix=[
            [0.0, 100.0, 100.0, 100.0],
            [15.0, 0.0, 30.0, 30.0],
            [15.0, 30.0, 0.0, 30.0],
            [15.0, 30.0, 30.0, 0.0],
            [8.0, 10.0, 10.0, 10.0],
        ],
    )
    base_actions = [
        ActionSpec(
            action_id="A_EXPENSIVE_F1",
            name="exp_f1",
            level=HierarchyLevel.L3,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.ONCE,
            nominal_cost=2.0,
            description="Expensive check isolating F1",
            outcome_alphabet=("PASS", "FAIL"),
        ),
        ActionSpec(
            action_id="A_F2",
            name="check_f2",
            level=HierarchyLevel.L1,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.ONCE,
            nominal_cost=0.4,
            description="Isolates F2",
            outcome_alphabet=("PASS", "FAIL"),
        ),
        ActionSpec(
            action_id="A_F3_NOISY",
            name="check_f3",
            level=HierarchyLevel.L1,
            target=TargetBackend.CUDA_GPU0,
            repeatability=Repeatability.REPEATABLE,
            max_repeats=3,
            nominal_cost=0.5,
            description="Noisy repeatable check for F3",
            outcome_alphabet=("PASS", "FAIL"),
        ),
    ]
    base_probs = np.array(
        [
            [[0.98, 0.02], [0.02, 0.98], [0.98, 0.02], [0.98, 0.02]],  # A_EXPENSIVE_F1
            [[0.98, 0.02], [0.98, 0.02], [0.02, 0.98], [0.98, 0.02]],  # A_F2
            [[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.35, 0.65]],  # A_F3_NOISY (intermittent)
        ],
        dtype=np.float64,
    )
    ch_base = ObservationChannel(
        state_ids=["H0", "F1", "F2", "F3"], action_specs=base_actions, probs=base_probs
    )

    b0 = np.array([0.25, 0.25, 0.25, 0.25])
    s0_base = PlannerState(belief=b0, action_counts=(0, 0, 0), remaining_budget=6.0)
    solver_base = ReferencePOMDPSolver(ch_base, loss, max_depth=4)
    res_base = solver_base.solve(s0_base)

    assert res_base.exact
    assert res_base.lower_bound <= res_base.upper_bound + 1e-9

    # Empirical paired policy comparison against certified V*
    policies = [
        StaticRunbookPolicy(ch_base, loss, max_steps=4),
        GreedyIGCostPolicy(ch_base, loss, max_steps=4),
        MyopicEVSIPolicy(ch_base, loss, max_steps=4),
        EC2Policy(ch_base, loss, max_steps=4),
        AxiomRolloutPolicy(ch_base, loss, lookahead_depth=2, max_steps=4),
        solver_base,
    ]
    summaries = paired_policy_comparison(
        channel=ch_base,
        loss_matrix=loss,
        policies=policies,
        prior=b0,
        budget=6.0,
        num_episodes=600,
        seed=3000,
        healthy_state_ids={"H0"},
        max_steps=4,
    )
    opt_summary = summaries["P5_OPT_REF"]
    # Certified V* must fall comfortably near empirical mean of P5_OPT_REF
    assert opt_summary.mean_total_cost <= summaries["P0_STATIC"].mean_total_cost + 0.5
    assert abs(opt_summary.mean_total_cost - res_base.upper_bound) < 0.75

    # Executable Knowledge Theorem: add a newly compiled cheap deterministic L0 probe for F1
    new_action = ActionSpec(
        action_id="A_COMPILED_L0_F1",
        name="compiled_l0_f1",
        level=HierarchyLevel.L0,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.10,
        description="Compiled executable regression probe for F1",
        outcome_alphabet=("PASS", "FAIL"),
    )
    ext_probs = np.concatenate([base_probs, base_probs[0:1]], axis=0)
    ch_ext = ObservationChannel(
        state_ids=["H0", "F1", "F2", "F3"],
        action_specs=base_actions + [new_action],
        probs=ext_probs,
    )
    s0_ext = PlannerState(belief=b0, action_counts=(0, 0, 0, 0), remaining_budget=6.0)
    res_ext = ReferencePOMDPSolver(ch_ext, loss, max_depth=4).solve(s0_ext)

    assert res_ext.exact
    # Expanding A with a cheaper probe MUST strictly lower V*(b0)
    assert res_ext.upper_bound < res_base.lower_bound


def test_reference_solver_matches_brute_force_dp_on_random_channels() -> None:
    """Verify Branch-and-Bound solver equals exact brute-force DP across random noisy channels."""
    rng = np.random.default_rng(2026)
    loss = LossMatrix(
        decision_ids=["ACCEPT", "DIAGNOSE:F1", "DIAGNOSE:F2", "ESCALATE"],
        state_ids=["H0", "F1", "F2"],
        matrix=[
            [0.0, 80.0, 80.0],
            [15.0, 0.0, 35.0],
            [15.0, 35.0, 0.0],
            [8.0, 10.0, 10.0],
        ],
    )
    for trial in range(5):
        actions = [
            ActionSpec(
                action_id=f"A{i}",
                name=f"a{i}",
                level=HierarchyLevel.L0,
                target=TargetBackend.CUDA_GPU0,
                repeatability=Repeatability.ONCE if i < 2 else Repeatability.REPEATABLE,
                max_repeats=1 if i < 2 else 2,
                nominal_cost=float(rng.uniform(0.2, 1.5)),
                description="",
                outcome_alphabet=("P", "B", "F"),
            )
            for i in range(3)
        ]
        raw = rng.dirichlet([0.6, 0.6, 0.6], size=(3, 3))
        ch = ObservationChannel(state_ids=["H0", "F1", "F2"], action_specs=actions, probs=raw)
        b0 = rng.dirichlet([1.0, 1.0, 1.0])
        s0 = PlannerState(belief=b0, action_counts=(0, 0, 0), remaining_budget=4.0)

        res = ReferencePOMDPSolver(ch, loss, max_depth=3).solve(s0)

        def brute_dp(
            st: PlannerState,
            depth: int,
            acts: list[ActionSpec] = actions,
            chan: ObservationChannel = ch,
        ) -> float:
            r, _, _ = loss.terminal_risk(st.belief)
            if depth == 0:
                return r
            best = r
            for a_i in admissible_actions(st, acts):
                c = acts[a_i].nominal_cost
                nc = list(st.action_counts)
                nc[a_i] += 1
                q = c
                for y_i in range(3):
                    post, py = chan.bayes_update(st.belief, a_i, y_i)
                    if py <= 1e-12:
                        continue
                    q += py * brute_dp(
                        PlannerState(post, tuple(nc), st.remaining_budget - c, st.steps_taken + 1),
                        depth - 1,
                        acts,
                        chan,
                    )
                best = min(best, q)
            return best

        exact_v = brute_dp(s0, 3)
        assert res.exact, f"Trial {trial} not exact"
        assert res.lower_bound == pytest.approx(exact_v, abs=1e-7)
        assert res.upper_bound == pytest.approx(exact_v, abs=1e-7)
