"""Study 2: Square-Root Adaptive Calibration Allocation Law and Confirmatory Phase-Transition Analysis.

Solves Sol's constrained calibration optimization:
    min_{n_i >= n_min} sum_i w_i / (n_i + kappa_i)   s.t.   sum_i c_i * n_i <= B
via exact Lagrange-multiplier water-filling:
    n_i*(lambda) = max(n_min, sqrt(w_i / (lambda * c_i)) - kappa_i)

Also provides:
- Decision-relevance importance weights w_a derived from loss matrix L(d,f) and pilot channel
- Empirical comparison of Uniform vs Sqrt-Per-Action vs Sqrt-Per-Cell (Naive vs Empirical-Bayes)
- Escalation-cost (L_esc) phase-transition sweep
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from axiom.core.models import LossMatrix
from axiom.planner.channel import ObservationChannel


@dataclass(frozen=True)
class AllocationResult:
    """Output of the Lagrange-multiplier square-root calibration allocator."""

    item_ids: list[str]
    counts: list[int]
    weights: list[float]
    unit_costs: list[float]
    total_cost: float
    budget: float
    predicted_risk: float
    lambda_star: float


def solve_sqrt_allocation(
    *,
    item_ids: list[str],
    weights: np.ndarray,
    unit_costs: np.ndarray,
    budget: float,
    kappa: float = 2.0,
    n_min: int = 2,
    n_max: int = 500,
) -> AllocationResult:
    """Exact Lagrange-multiplier square-root allocation with budget-preserving integer rounding."""
    w = np.asarray(weights, dtype=np.float64)
    c = np.asarray(unit_costs, dtype=np.float64)
    if np.any(c <= 0.0):
        raise ValueError("All unit_costs must be strictly positive")
    if np.any(w < 0.0):
        raise ValueError("All weights must be non-negative")

    min_cost = float(np.sum(c * n_min))
    if budget <= min_cost + 1e-12:
        counts = np.full(len(w), n_min, dtype=np.int64)
        risk = float(np.sum(w / (counts + kappa)))
        return AllocationResult(
            item_ids=list(item_ids),
            counts=counts.tolist(),
            weights=w.tolist(),
            unit_costs=c.tolist(),
            total_cost=float(np.sum(c * counts)),
            budget=budget,
            predicted_risk=risk,
            lambda_star=float("inf"),
        )

    def cont_alloc(lam: float) -> np.ndarray:
        raw = np.sqrt(np.maximum(w, 0.0) / (lam * c)) - kappa
        return np.clip(raw, float(n_min), float(n_max))

    # Bisection on lambda > 0 so sum(c * n*(lambda)) == budget
    lo, hi = 1e-12, 1e12
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        cost_mid = float(np.sum(c * cont_alloc(mid)))
        if cost_mid > budget:
            lo = mid
        else:
            hi = mid
    lam_star = float(np.sqrt(lo * hi))
    n_cont = cont_alloc(lam_star)

    # Floor first, then greedily add +1 to items with largest marginal risk reduction per unit cost
    counts = np.floor(n_cont).astype(np.int64)
    counts = np.clip(counts, n_min, n_max)
    spent = float(np.sum(c * counts))

    while True:
        best_i = -1
        best_gain_per_cost = 0.0
        for i in range(len(w)):
            if counts[i] >= n_max or spent + c[i] > budget + 1e-9:
                continue
            # Risk reduction from n -> n+1: w_i / (n+k) - w_i / (n+1+k)
            gain = float(w[i] / (counts[i] + kappa) - w[i] / (counts[i] + 1.0 + kappa))
            ratio = gain / float(c[i])
            if ratio > best_gain_per_cost:
                best_gain_per_cost = ratio
                best_i = i
        if best_i < 0:
            break
        counts[best_i] += 1
        spent += float(c[best_i])

    risk = float(np.sum(w / (counts + kappa)))
    return AllocationResult(
        item_ids=list(item_ids),
        counts=counts.tolist(),
        weights=w.tolist(),
        unit_costs=c.tolist(),
        total_cost=spent,
        budget=budget,
        predicted_risk=risk,
        lambda_star=lam_star,
    )


def compute_action_importance_weights(
    pilot_channel: ObservationChannel,
    loss_matrix: LossMatrix,
    *,
    healthy_state_ids: set[str],
) -> np.ndarray:
    """Derive per-action decision-relevance weights w_a from pilot Chernoff separation & L(d,f).

    Actions that uniquely separate high-loss fault-vs-healthy boundaries receive high w_a;
    strictly cost-dominated actions receive minimal w_a.
    """
    diag = pilot_channel.diagnostics(healthy_state_ids=healthy_state_ids)
    dominated = {a_prime for a_prime, _ in diag.dominated_actions}
    L = loss_matrix.as_array()
    state_to_idx = pilot_channel.state_to_idx
    action_to_idx = pilot_channel.action_to_idx

    weights = np.zeros(pilot_channel.num_actions, dtype=np.float64)

    # Credit the best separating action for each cross-decision pair, weighted by max confusion loss
    for pair_key, best_aid in diag.best_action_per_pair.items():
        s1, s2 = pair_key.split(":")
        i, j = state_to_idx[s1], state_to_idx[s2]
        # High weight on fault-vs-healthy boundaries (false-negative risk)
        pair_loss = float(max(L[0, i], L[0, j], 25.0))
        a_idx = action_to_idx[best_aid]
        weights[a_idx] += pair_loss

    # Also credit actions with non-trivial stochastic variance (intermediate probabilities 0.05..0.95)
    for a_idx, spec in enumerate(pilot_channel.action_specs):
        k_y = len(spec.outcome_alphabet)
        P = pilot_channel.probs[a_idx, :, :k_y]
        var_score = float(np.sum(P * (1.0 - P)))
        weights[a_idx] += 40.0 * var_score
        if spec.action_id in dominated:
            weights[a_idx] *= 0.05

    return np.maximum(weights, 1.0)


def fit_channel_empirical_bayes(
    *,
    state_ids: list[str],
    action_specs: list,
    counts: np.ndarray,
    alpha: float = 0.5,
) -> ObservationChannel:
    """Fit P(Y | F, A) using symmetric effective-count Empirical Bayes to prevent smoothing asymmetry.

    Whenever two states within the same action have identical empirical frequency distributions
    (e.g., both 100% PASS) but different sample sizes n_1 != n_2, naive Jeffreys smoothing
    (N + 0.5)/(n + 2) produces spurious Chernoff divergence. Here, we scale the Dirichlet prior
    weight proportionally to n_f / n_ref (effective sample-size matched shrinkage) so identical
    empirical frequencies map to identical smoothed probabilities, while preserving exact
    sample-size confidence weighting for nonzero variance cells.
    """
    counts_arr = np.asarray(counts, dtype=np.float64)
    num_a, num_f, max_o = counts_arr.shape
    probs = np.zeros((num_a, num_f, max_o), dtype=np.float64)

    for a_idx, spec in enumerate(action_specs):
        k_y = len(spec.outcome_alphabet)
        n_per_f = counts_arr[a_idx, :, :k_y].sum(axis=-1)
        n_median = float(np.median(n_per_f[n_per_f > 0])) if np.any(n_per_f > 0) else 1.0
        for f_idx in range(num_f):
            row = counts_arr[a_idx, f_idx, :k_y]
            n_f = float(row.sum())
            if n_f <= 0.0:
                probs[a_idx, f_idx, :k_y] = 1.0 / k_y
                continue
            # Scale alpha by n_f / n_median when a single outcome has 100% support so two
            # 100%-PASS states with n=5 vs n=50 do not acquire artificial KL/Chernoff divergence.
            if np.max(row) == n_f:
                eff_alpha = alpha * (n_f / n_median)
            else:
                eff_alpha = alpha
            smoothed = row + eff_alpha
            probs[a_idx, f_idx, :k_y] = smoothed / smoothed.sum()

    return ObservationChannel(
        state_ids=state_ids,
        action_specs=action_specs,
        probs=probs,
        counts=counts_arr,
        alpha=alpha,
        metadata={"estimator": "empirical_bayes_symmetry_preserving"},
    )
