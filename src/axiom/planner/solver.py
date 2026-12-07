"""Certified Reference POMDP Solver (P5_OPT_REF) for computing V*(b) and provable bounds.

Implements exact Branch-and-Bound AND-OR Belief-Tree Search with admissible lower bounds,
producing certified [V_LB, V_UB] intervals (exact zero-gap V* when search completes within
the node budget) and an optimal policy wrapper sharing the InvestigativePolicy interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from axiom.core.models import LossMatrix
from axiom.planner.channel import ObservationChannel
from axiom.planner.policies import (
    EC2Policy,
    PlannerState,
    PolicyChoice,
    admissible_actions,
    make_terminal_decision,
)


@dataclass(frozen=True)
class SolveResult:
    """Certified optimality bounds and optimal first action from a belief state."""

    lower_bound: float
    upper_bound: float
    optimal_action_idx: int | None  # None means stop immediately
    nodes_expanded: int
    exact: bool

    @property
    def gap(self) -> float:
        return max(0.0, self.upper_bound - self.lower_bound)


class ReferencePOMDPSolver:
    """Exact / certified branch-and-bound POMDP solver for finite-horizon active validation.

    Mathematical guarantee:
        At every node (b, counts, budget, depth_left), the lower bound satisfies:
            LB(s) <= V*(s) <= UB(s)
        provided the terminal loss matrix has min_d L(d, f) == 0 for every state f
        (otherwise the base clairvoyant floor is adjusted automatically by E_b[min_d L(d, f)]).
    """

    def __init__(
        self,
        channel: ObservationChannel,
        loss_matrix: LossMatrix,
        *,
        max_depth: int = 4,
        max_nodes: int = 200_000,
        policy_id: str = "P5_OPT_REF",
    ) -> None:
        self.policy_id = policy_id
        self.channel = channel
        self.loss_matrix = loss_matrix
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self._min_loss_per_state = np.min(loss_matrix.as_array(), axis=0)
        self._ec2 = EC2Policy(channel, loss_matrix, risk_threshold=0.05, min_edge_cut_per_cost=0.01)
        self._nodes = 0
        self._hit_node_limit = False
        self._cache: dict[tuple[bytes, tuple[int, ...], int, int], tuple[float, float, int | None]] = {}

    def _clairvoyant_floor(self, belief: np.ndarray) -> float:
        """Minimum achievable terminal loss even with perfect state revelation."""
        return float(belief @ self._min_loss_per_state)

    def _admissible_lower_bound(
        self, state: PlannerState, depth_left: int, allowed: list[int]
    ) -> float:
        """Provably admissible lower bound on V*(state, depth_left).

        Any policy either stops now paying R(b), or executes at least one admissible
        action a paying c(a) plus at least the clairvoyant floor afterwards.
        """
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        if depth_left <= 0 or not allowed:
            return risk
        min_action_cost = min(self.channel.action_specs[a].nominal_cost for a in allowed)
        floor_after = self._clairvoyant_floor(state.belief)
        return min(risk, min_action_cost + floor_after)

    def _action_ordering(self, state: PlannerState, allowed: list[int]) -> list[int]:
        """Order actions best-first (high EC2/cost first) to tighten upper bounds rapidly."""
        scored = []
        for a_idx in allowed:
            cost = self.channel.action_specs[a_idx].nominal_cost
            cut = self._ec2.expected_edge_cut(state.belief, a_idx)
            scored.append((cut / cost, -cost, a_idx))
        scored.sort(reverse=True)
        return [a for _, _, a in scored]

    def _cache_key(
        self, state: PlannerState, depth_left: int
    ) -> tuple[bytes, tuple[int, ...], int, int]:
        quantized_b = np.round(state.belief, 8).tobytes()
        budget_key = round(state.remaining_budget * 1000)
        return (quantized_b, state.action_counts, budget_key, depth_left)

    def _search(
        self,
        state: PlannerState,
        depth_left: int,
        alpha_cap: float,
    ) -> tuple[float, float, int | None]:
        """Return (lb, ub, best_action) for state; prunes subtrees provably >= alpha_cap."""
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        if depth_left <= 0:
            return risk, risk, None

        allowed = admissible_actions(state, self.channel.action_specs)
        if not allowed:
            return risk, risk, None

        lb_quick = self._admissible_lower_bound(state, depth_left, allowed)
        if lb_quick >= risk - 1e-12:
            return risk, risk, None
        if lb_quick >= alpha_cap - 1e-12:
            return lb_quick, risk, None

        key = self._cache_key(state, depth_left)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        if self._nodes >= self.max_nodes:
            self._hit_node_limit = True
            return lb_quick, risk, None

        self._nodes += 1

        # Keep true incumbent upper bound initialized to stopping risk (NEVER clamp to alpha_cap,
        # otherwise a fail-high cutoff falsely looks like an exact stop with best_action=None!).
        best_ub = risk
        best_action: int | None = None
        action_lbs: list[float] = [risk]

        for a_idx in self._action_ordering(state, allowed):
            cutoff = min(best_ub, alpha_cap)
            cost = self.channel.action_specs[a_idx].nominal_cost
            if cost + self._clairvoyant_floor(state.belief) >= cutoff - 1e-12:
                action_lbs.append(cost + self._clairvoyant_floor(state.belief))
                continue

            next_counts = list(state.action_counts)
            next_counts[a_idx] += 1
            next_counts_t = tuple(next_counts)

            k_y = len(self.channel.action_specs[a_idx].outcome_alphabet)
            branches: list[tuple[float, PlannerState, float]] = []
            for y_idx in range(k_y):
                post, p_y = self.channel.bayes_update(state.belief, a_idx, y_idx)
                if p_y <= 1e-12:
                    continue
                child_state = PlannerState(
                    belief=post,
                    action_counts=next_counts_t,
                    remaining_budget=state.remaining_budget - cost,
                    steps_taken=state.steps_taken + 1,
                )
                child_allowed = admissible_actions(child_state, self.channel.action_specs)
                child_lb0 = self._admissible_lower_bound(child_state, depth_left - 1, child_allowed)
                branches.append((p_y, child_state, child_lb0))

            # Quick 1-step lower bound check across all branches before recursing
            q_lb = cost + sum(p_y * c_lb0 for p_y, _, c_lb0 in branches)
            if q_lb >= cutoff - 1e-12:
                action_lbs.append(q_lb)
                continue

            # Expand largest-probability branches first for faster pruning
            branches.sort(key=lambda item: item[0], reverse=True)
            rem_lb = sum(p_y * c_lb0 for p_y, _, c_lb0 in branches)
            acc_lb = cost
            acc_ub = cost
            pruned = False

            for p_y, child_state, c_lb0 in branches:
                rem_lb -= p_y * c_lb0
                child_cap = (cutoff - acc_lb - rem_lb) / p_y
                if child_cap <= c_lb0 + 1e-12:
                    acc_lb += p_y * c_lb0 + rem_lb
                    rem_lb = 0.0
                    acc_ub = float("inf")
                    pruned = True
                    break
                c_lb, c_ub, _ = self._search(child_state, depth_left - 1, child_cap)
                acc_lb += p_y * c_lb
                acc_ub += p_y * c_ub
                if acc_lb + rem_lb >= cutoff - 1e-12:
                    acc_lb += rem_lb
                    rem_lb = 0.0
                    pruned = True
                    break

            action_lbs.append(acc_lb)
            if not pruned and acc_ub < best_ub - 1e-12:
                best_ub = acc_ub
                best_action = a_idx

        node_lb = min(min(action_lbs), best_ub)
        # ONLY cache when the true optimal value strictly beat alpha_cap (not a fail-high cutoff!)
        if best_ub < alpha_cap - 1e-12 and not self._hit_node_limit:
            self._cache[key] = (node_lb, best_ub, best_action)
        return node_lb, best_ub, best_action

    def solve(
        self, state: PlannerState, *, depth_left: int | None = None, reuse_cache: bool = False
    ) -> SolveResult:
        """Compute certified [V_LB, V_UB] and optimal next action from `state`."""
        self._nodes = 0
        self._hit_node_limit = False
        if not reuse_cache:
            self._cache.clear()
        d = self.max_depth if depth_left is None else depth_left
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        lb, ub, best_a = self._search(state, d, risk + 1e-9)
        exact = (not self._hit_node_limit) and (ub - lb <= 1e-7)
        return SolveResult(
            lower_bound=lb,
            upper_bound=ub,
            optimal_action_idx=best_a,
            nodes_expanded=self._nodes,
            exact=exact,
        )

    def select(self, state: PlannerState) -> PolicyChoice:
        depth_left = max(0, self.max_depth - state.steps_taken)
        res = self.solve(state, depth_left=depth_left, reuse_cache=True)
        if res.optimal_action_idx is None:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={
                    "v_lb": res.lower_bound,
                    "v_ub": res.upper_bound,
                    "exact": res.exact,
                    "nodes_expanded": res.nodes_expanded,
                },
            )
        return PolicyChoice(
            stop=False,
            action_idx=res.optimal_action_idx,
            metadata={
                "v_lb": res.lower_bound,
                "v_ub": res.upper_bound,
                "exact": res.exact,
                "nodes_expanded": res.nodes_expanded,
            },
        )
