"""Unit tests for Study 1: diagnostic information loss (DPI) and optimal probe placement."""

from __future__ import annotations

import numpy as np
import pytest

from axiom.observability.info_loss import (
    empirical_mi_bits,
    measure_transformation_loss,
    optimize_probe_placement,
)


def test_data_processing_inequality_and_exact_bit_loss() -> None:
    # 4 equally likely fault states -> H(F) = 2.0 bits
    f = ["F0", "F1", "F2", "F3"] * 25
    # Pre-transform observation uniquely identifies all 4 states -> I(F; X_pre) = 2.0 bits
    x_pre = np.array([0, 1, 2, 3] * 25)
    # Deterministic many-to-one collapse merges {0,1}->0 and {2,3}->1 -> I(F; X_post) = 1.0 bit
    x_post = np.array([0, 0, 1, 1] * 25)

    rep = measure_transformation_loss(
        transform_id="test_collapse",
        description="2-to-1 deterministic collapse",
        fault_labels=f,
        x_pre_discrete=x_pre,
        x_post_discrete=x_post,
    )
    assert rep.h_fault_bits == pytest.approx(2.0, abs=1e-9)
    assert rep.mi_pre_bits == pytest.approx(2.0, abs=1e-9)
    assert rep.mi_post_bits == pytest.approx(1.0, abs=1e-9)
    assert rep.info_loss_bits == pytest.approx(1.0, abs=1e-9)
    assert rep.retention_ratio == pytest.approx(0.5, abs=1e-9)


def test_optimal_probe_placement_prefers_upstream_pre_loss_node() -> None:
    f = ["F0", "F1", "F2", "F3"] * 20
    obs = {
        "upstream_pre_barrier": np.array([0, 1, 2, 3] * 20),  # 2.0 bits
        "downstream_post_barrier": np.array([0, 0, 1, 1] * 20),  # 1.0 bit
        "noisy_summary": np.array([0, 0, 0, 1] * 20),
    }
    costs = {"upstream_pre_barrier": 0.5, "downstream_post_barrier": 0.4, "noisy_summary": 0.1}
    res = optimize_probe_placement(fault_labels=f, node_observations=obs, node_costs=costs, budget=0.6)
    assert res.selected_nodes == ["upstream_pre_barrier"]
    assert res.joint_mi_bits == pytest.approx(2.0, abs=1e-9)
    assert empirical_mi_bits(np.asarray(f), obs["downstream_post_barrier"]) == pytest.approx(1.0)
