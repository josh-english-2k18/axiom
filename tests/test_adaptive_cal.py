"""Unit tests for Study 2: square-root calibration allocation and Empirical-Bayes smoothing symmetry."""

from __future__ import annotations

import numpy as np
import pytest

from axiom.core.models import ActionSpec, HierarchyLevel, Repeatability, TargetBackend
from axiom.planner.adaptive_cal import fit_channel_empirical_bayes, solve_sqrt_allocation
from axiom.planner.channel import ObservationChannel


def test_sqrt_allocation_respects_budget_and_beats_uniform() -> None:
    ids = ["A_cheap_high", "A_cheap_low", "A_exp_high", "A_exp_low"]
    weights = np.array([500.0, 5.0, 500.0, 5.0])
    costs = np.array([0.1, 0.1, 2.0, 2.0])
    budget = 40.0

    alloc = solve_sqrt_allocation(
        item_ids=ids, weights=weights, unit_costs=costs, budget=budget, kappa=2.0, n_min=2
    )
    assert alloc.total_cost <= budget + 1e-6
    # High-weight cheap item gets far more samples than low-weight expensive item
    assert alloc.counts[0] > alloc.counts[1]
    assert alloc.counts[0] > alloc.counts[2] > alloc.counts[3]

    # Compare predicted calibration risk against uniform allocation at the same budget
    n_unif = int(budget // float(costs.sum()))
    unif_risk = float(np.sum(weights / (n_unif + 2.0)))
    assert alloc.predicted_risk < unif_risk


def test_empirical_bayes_eliminates_unequal_n_smoothing_bias() -> None:
    spec = ActionSpec(
        action_id="A0",
        name="probe",
        level=HierarchyLevel.L0,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.1,
        description="",
        outcome_alphabet=("PASS", "BORDERLINE", "FAIL", "ERROR"),
    )
    # F0 has 5 PASS / 0 fail; F1 has 50 PASS / 0 fail -> identical empirical distribution!
    counts = np.array([[[5, 0, 0, 0], [50, 0, 0, 0]]], dtype=np.float64)

    ch_naive = ObservationChannel.from_counts(
        state_ids=["F0", "F1"], action_specs=[spec], counts=counts, alpha=0.5
    )
    # Naive Jeffreys creates spurious nonzero Chernoff divergence!
    c_naive = ch_naive.chernoff_information(ch_naive.probs[0, 0], ch_naive.probs[0, 1])
    assert c_naive > 0.02

    # Empirical-Bayes symmetry-preserving estimator yields EXACT 0.0 Chernoff!
    ch_eb = fit_channel_empirical_bayes(
        state_ids=["F0", "F1"], action_specs=[spec], counts=counts, alpha=0.5
    )
    c_eb = ch_eb.chernoff_information(ch_eb.probs[0, 0], ch_eb.probs[0, 1])
    assert c_eb == pytest.approx(0.0, abs=1e-12)
