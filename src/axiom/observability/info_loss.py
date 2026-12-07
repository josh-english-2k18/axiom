"""Empirical diagnostic information loss D_v = I(F; X_pre | X_post) and optimal graph observability."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class TransformationLossReport:
    """Measured diagnostic information loss across a computational transformation g_v: X_pre -> X_post."""

    transform_id: str
    description: str
    fault_states: list[str]
    samples_per_state: int
    h_fault_bits: float
    mi_pre_bits: float
    mi_post_bits: float
    mi_joint_bits: float
    info_loss_bits: float  # D_v = I(F; X_pre | X_post) = I(F; X_pre, X_post) - I(F; X_post)
    info_loss_ci95: tuple[float, float]
    retention_ratio: float  # I(F; X_post) / max(I(F; X_pre), eps)
    raw_summary: dict[str, float]


@dataclass(frozen=True)
class ProbePlacementResult:
    """Optimal subset of instrumentation nodes S* maximizing I(F; X_S) under overhead budget."""

    budget: float
    selected_nodes: list[str]
    total_overhead_cost: float
    joint_mi_bits: float
    entropy_bits: float
    coverage_fraction: float


def empirical_mi_bits(f_labels: np.ndarray, x_bins: np.ndarray) -> float:
    """Exact plugin mutual information I(F; X) in bits from discrete label arrays."""
    f_vals, f_inv = np.unique(f_labels, return_inverse=True)
    x_vals, x_inv = np.unique(x_bins, return_inverse=True)
    n = len(f_labels)
    if n == 0 or len(f_vals) <= 1 or len(x_vals) <= 1:
        return 0.0
    joint = np.zeros((len(f_vals), len(x_vals)), dtype=np.float64)
    np.add.at(joint, (f_inv, x_inv), 1.0)
    p_fx = joint / n
    p_f = p_fx.sum(axis=1, keepdims=True)
    p_x = p_fx.sum(axis=0, keepdims=True)
    mask = p_fx > 0.0
    mi = float(np.sum(p_fx[mask] * np.log2(p_fx[mask] / (p_f @ p_x)[mask])))
    return max(0.0, mi)


def quantize_feature(values: np.ndarray, *, num_bins: int = 4) -> np.ndarray:
    """Quantize continuous scalar measurements into discrete bins using quantile edges."""
    arr = np.asarray(values, dtype=np.float64)
    # Replace non-finite values with a dedicated sentinel bin
    finite_mask = np.isfinite(arr)
    bins = np.full(len(arr), num_bins, dtype=np.int64)
    if not np.any(finite_mask):
        return bins
    f_arr = arr[finite_mask]
    if np.allclose(f_arr, f_arr[0], atol=1e-12):
        bins[finite_mask] = 0
        return bins
    edges = np.quantile(f_arr, np.linspace(0.0, 1.0, num_bins + 1)[1:-1])
    edges = np.unique(edges)
    bins[finite_mask] = np.digitize(f_arr, edges, right=False)
    return bins


def measure_transformation_loss(
    *,
    transform_id: str,
    description: str,
    fault_labels: list[str],
    x_pre_discrete: np.ndarray,
    x_post_discrete: np.ndarray,
    raw_summary: dict[str, float] | None = None,
    bootstrap_reps: int = 400,
    seed: int = 2026,
) -> TransformationLossReport:
    """Compute exact empirical D_v = I(F; X_pre | X_post) = I(F; X_pre, X_post) - I(F; X_post) in bits.

    Works both when X_post = g_v(X_pre) is deterministic (where I(F; X_pre, X_post) == I(F; X_pre))
    and when g_v adds physical noise/jitter (preserving the exact chain rule).
    """
    f_arr = np.asarray(fault_labels)
    pre_arr = np.asarray(x_pre_discrete, dtype=np.int64)
    post_arr = np.asarray(x_post_discrete, dtype=np.int64)
    if not (len(f_arr) == len(pre_arr) == len(post_arr)):
        raise ValueError("Mismatched sample lengths")

    # Joint discrete code (X_pre, X_post)
    stride = int(post_arr.max() - post_arr.min() + 2) if len(post_arr) else 2
    joint_code = (pre_arr - pre_arr.min()) * stride + (post_arr - post_arr.min())

    unique_f, counts_f = np.unique(f_arr, return_counts=True)
    p_f = counts_f / counts_f.sum()
    h_f = float(-np.sum(p_f * np.log2(p_f)))

    mi_pre = empirical_mi_bits(f_arr, pre_arr)
    mi_post = empirical_mi_bits(f_arr, post_arr)
    mi_joint = empirical_mi_bits(f_arr, joint_code)
    d_v = max(0.0, mi_joint - mi_post)

    # Stratified bootstrap 95% CI on D_v (resampling within each fault class)
    rng = np.random.default_rng(seed)
    idx_by_f = [np.where(f_arr == u)[0] for u in unique_f]
    boot_d = np.empty(bootstrap_reps, dtype=np.float64)
    for b in range(bootstrap_reps):
        sampled = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in idx_by_f])
        mj = empirical_mi_bits(f_arr[sampled], joint_code[sampled])
        mp = empirical_mi_bits(f_arr[sampled], post_arr[sampled])
        boot_d[b] = max(0.0, mj - mp)

    ci_low, ci_high = float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))
    retention = mi_post / max(mi_pre, 1e-12) if mi_pre > 1e-12 else 1.0

    return TransformationLossReport(
        transform_id=transform_id,
        description=description,
        fault_states=unique_f.tolist(),
        samples_per_state=round(len(f_arr) / max(1, len(unique_f))),
        h_fault_bits=h_f,
        mi_pre_bits=mi_pre,
        mi_post_bits=mi_post,
        mi_joint_bits=mi_joint,
        info_loss_bits=d_v,
        info_loss_ci95=(ci_low, ci_high),
        retention_ratio=retention,
        raw_summary=dict(raw_summary or {}),
    )


def optimize_probe_placement(
    *,
    fault_labels: list[str],
    node_observations: dict[str, np.ndarray],
    node_costs: dict[str, float],
    budget: float,
    max_probes: int | None = None,
) -> ProbePlacementResult:
    """Exact optimal subset selection maximizing joint I(F; X_S) subject to sum_{v in S} c(v) <= budget.

    Uses exact search when |V| <= 14 and submodular greedy fallback otherwise.
    """
    f_arr = np.asarray(fault_labels)
    _unique_f, counts_f = np.unique(f_arr, return_counts=True)
    p_f = counts_f / counts_f.sum()
    h_f = float(-np.sum(p_f * np.log2(p_f)))

    nodes = list(node_observations.keys())
    obs_arrays = {k: np.asarray(v, dtype=np.int64) for k, v in node_observations.items()}

    def joint_code(subset: tuple[str, ...]) -> np.ndarray:
        if not subset:
            return np.zeros(len(f_arr), dtype=np.int64)
        code = obs_arrays[subset[0]].copy()
        code -= code.min()
        for name in subset[1:]:
            arr = obs_arrays[name] - obs_arrays[name].min()
            radix = int(arr.max()) + 2
            code = code * radix + arr
        return code

    limit = len(nodes) if max_probes is None else min(len(nodes), max_probes)
    best_subset: tuple[str, ...] = ()
    best_mi = 0.0
    best_cost = 0.0

    if len(nodes) <= 14:
        for r in range(1, limit + 1):
            for subset in combinations(nodes, r):
                cost = sum(node_costs[v] for v in subset)
                if cost > budget + 1e-12:
                    continue
                mi = empirical_mi_bits(f_arr, joint_code(subset))
                if mi > best_mi + 1e-9 or (abs(mi - best_mi) <= 1e-9 and cost < best_cost):
                    best_mi = mi
                    best_subset = subset
                    best_cost = cost
    else:
        # Lazy cost-normalized greedy (adaptive-submodular approximation)
        chosen: list[str] = []
        spent = 0.0
        cur_mi = 0.0
        while len(chosen) < limit:
            cand_best = None
            cand_ratio = 0.0
            cand_mi = cur_mi
            for v in nodes:
                if v in chosen or spent + node_costs[v] > budget + 1e-12:
                    continue
                mi = empirical_mi_bits(f_arr, joint_code(tuple(chosen + [v])))
                gain = mi - cur_mi
                ratio = gain / max(node_costs[v], 1e-9)
                if ratio > cand_ratio:
                    cand_ratio = ratio
                    cand_best = v
                    cand_mi = mi
            if cand_best is None or cand_ratio <= 1e-9:
                break
            chosen.append(cand_best)
            spent += node_costs[cand_best]
            cur_mi = cand_mi
        best_subset = tuple(chosen)
        best_mi = cur_mi
        best_cost = spent

    return ProbePlacementResult(
        budget=budget,
        selected_nodes=list(best_subset),
        total_overhead_cost=best_cost,
        joint_mi_bits=best_mi,
        entropy_bits=h_f,
        coverage_fraction=best_mi / max(h_f, 1e-12),
    )
