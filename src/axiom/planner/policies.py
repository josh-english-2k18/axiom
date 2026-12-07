"""Investigative policies P0-P4 sharing a single blinded POMDP interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from axiom.core.models import ActionSpec, LossMatrix, Repeatability, TerminalDecision
from axiom.planner.channel import ObservationChannel


@dataclass(frozen=True)
class PlannerState:
    """Augmented belief state s_t = (b_t, action_counts, remaining_budget, steps_taken)."""

    belief: np.ndarray
    action_counts: tuple[int, ...]
    remaining_budget: float
    steps_taken: int = 0


@dataclass(frozen=True)
class PolicyChoice:
    """Decision emitted at step t: either execute action_idx or stop with terminal decision."""

    stop: bool
    action_idx: int | None = None
    decision: TerminalDecision | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class InvestigativePolicy(Protocol):
    policy_id: str

    def select(self, state: PlannerState) -> PolicyChoice:
        ...


def admissible_actions(
    state: PlannerState,
    action_specs: list[ActionSpec],
    *,
    max_steps: int | None = None,
) -> list[int]:
    """Return admissible action indices enforcing ONCE vs REPEATABLE and budget constraints."""
    if max_steps is not None and state.steps_taken >= max_steps:
        return []
    allowed: list[int] = []
    for idx, spec in enumerate(action_specs):
        if spec.nominal_cost > state.remaining_budget + 1e-12:
            continue
        used = state.action_counts[idx]
        if spec.repeatability == Repeatability.ONCE:
            if used == 0:
                allowed.append(idx)
        else:
            if used < spec.max_repeats:
                allowed.append(idx)
    return allowed


def make_terminal_decision(belief: np.ndarray, loss_matrix: LossMatrix) -> TerminalDecision:
    risk, _, decision_id = loss_matrix.terminal_risk(belief)
    predicted_state: str | None = None
    if decision_id.startswith("DIAGNOSE:"):
        predicted_state = decision_id.split(":", 1)[1]
    posterior_conf = float(np.max(belief))
    return TerminalDecision(
        decision_id=decision_id,
        predicted_state=predicted_state,
        expected_risk=risk,
        posterior_confidence=posterior_conf,
    )


def build_equivalence_classes(loss_matrix: LossMatrix) -> np.ndarray:
    """Map each state f to its optimal zero-loss terminal decision index d*(f)."""
    L = loss_matrix.as_array()  # (|D|, |F|)
    return np.argmin(L, axis=0)


class StaticRunbookPolicy:
    """P0_STATIC: Fixed pre-ordered runbook stopping when terminal risk <= risk_threshold."""

    def __init__(
        self,
        channel: ObservationChannel,
        loss_matrix: LossMatrix,
        *,
        action_order: list[int] | None = None,
        risk_threshold: float = 0.5,
        max_steps: int | None = None,
        policy_id: str = "P0_STATIC",
    ) -> None:
        self.policy_id = policy_id
        self.channel = channel
        self.loss_matrix = loss_matrix
        self.risk_threshold = risk_threshold
        self.max_steps = max_steps
        self.action_order = (
            list(action_order) if action_order is not None else list(range(channel.num_actions))
        )

    def select(self, state: PlannerState) -> PolicyChoice:
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        if risk <= self.risk_threshold:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "risk_threshold", "terminal_risk": risk},
            )
        allowed = set(admissible_actions(state, self.channel.action_specs, max_steps=self.max_steps))
        for a_idx in self.action_order:
            if a_idx in allowed:
                return PolicyChoice(stop=False, action_idx=a_idx, metadata={"terminal_risk": risk})
        return PolicyChoice(
            stop=True,
            decision=make_terminal_decision(state.belief, self.loss_matrix),
            metadata={"reason": "exhausted", "terminal_risk": risk},
        )


class GreedyIGCostPolicy:
    """P1_GREEDY_IG: Maximizes Shannon mutual information per unit execution cost."""

    def __init__(
        self,
        channel: ObservationChannel,
        loss_matrix: LossMatrix,
        *,
        risk_threshold: float = 0.5,
        min_ig_per_cost: float = 0.05,
        max_steps: int | None = None,
        policy_id: str = "P1_GREEDY_IG",
    ) -> None:
        self.policy_id = policy_id
        self.channel = channel
        self.loss_matrix = loss_matrix
        self.risk_threshold = risk_threshold
        self.min_ig_per_cost = min_ig_per_cost
        self.max_steps = max_steps

    def select(self, state: PlannerState) -> PolicyChoice:
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        if risk <= self.risk_threshold:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "risk_threshold", "terminal_risk": risk},
            )
        allowed = admissible_actions(state, self.channel.action_specs, max_steps=self.max_steps)
        if not allowed:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "no_admissible_actions", "terminal_risk": risk},
            )

        best_a = -1
        best_score = -1.0
        best_ig = 0.0
        for a_idx in allowed:
            ig = self.channel.expected_information_gain(state.belief, a_idx)
            score = ig / self.channel.action_specs[a_idx].nominal_cost
            if score > best_score:
                best_score = score
                best_a = a_idx
                best_ig = ig

        if best_score < self.min_ig_per_cost:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "min_ig_per_cost", "best_score": best_score, "terminal_risk": risk},
            )
        return PolicyChoice(
            stop=False,
            action_idx=best_a,
            metadata={"ig_nats": best_ig, "ig_per_cost": best_score, "terminal_risk": risk},
        )


class MyopicEVSIPolicy:
    """P2_EVSI: One-step Expected Value of Sample Information per unit cost.

    Computes EVSI(a) = R(b) - E_Y[R(b^{a, Y})].
    Stops when no action has positive net 1-step value (EVSI(a) <= c(a)), unless
    `ig_fallback_when_zero=True` allows escaping flat 1-step EVSI plateaus via IG/cost.
    """

    def __init__(
        self,
        channel: ObservationChannel,
        loss_matrix: LossMatrix,
        *,
        ig_fallback_when_zero: bool = True,
        min_fallback_ig_per_cost: float = 0.25,
        max_steps: int | None = None,
        policy_id: str = "P2_EVSI",
    ) -> None:
        self.policy_id = policy_id
        self.channel = channel
        self.loss_matrix = loss_matrix
        self.ig_fallback_when_zero = ig_fallback_when_zero
        self.min_fallback_ig_per_cost = min_fallback_ig_per_cost
        self.max_steps = max_steps

    def one_step_evsi(self, belief: np.ndarray, action_idx: int, current_risk: float) -> float:
        k_y = len(self.channel.action_specs[action_idx].outcome_alphabet)
        exp_post_risk = 0.0
        for y_idx in range(k_y):
            post, p_y = self.channel.bayes_update(belief, action_idx, y_idx)
            if p_y <= 0.0:
                continue
            r_post, _, _ = self.loss_matrix.terminal_risk(post)
            exp_post_risk += p_y * r_post
        return max(0.0, current_risk - exp_post_risk)

    def select(self, state: PlannerState) -> PolicyChoice:
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        allowed = admissible_actions(state, self.channel.action_specs, max_steps=self.max_steps)
        if not allowed:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "no_admissible_actions", "terminal_risk": risk},
            )

        best_a = -1
        best_ratio = 0.0
        best_net = -float("inf")
        for a_idx in allowed:
            cost = self.channel.action_specs[a_idx].nominal_cost
            evsi = self.one_step_evsi(state.belief, a_idx, risk)
            net = evsi - cost
            ratio = evsi / cost
            if net > 0.0 and ratio > best_ratio:
                best_ratio = ratio
                best_a = a_idx
                best_net = net

        if best_a >= 0:
            return PolicyChoice(
                stop=False,
                action_idx=best_a,
                metadata={"evsi_per_cost": best_ratio, "net_evsi": best_net, "terminal_risk": risk},
            )

        # Optional escape when 1-step EVSI is flat (requires >=2 steps to cross decision boundary)
        if self.ig_fallback_when_zero and risk > min(
            self.channel.action_specs[a].nominal_cost for a in allowed
        ):
            fb_a = -1
            fb_score = -1.0
            for a_idx in allowed:
                cost = self.channel.action_specs[a_idx].nominal_cost
                if cost >= risk:
                    continue
                score = self.channel.expected_information_gain(state.belief, a_idx) / cost
                if score > fb_score:
                    fb_score = score
                    fb_a = a_idx
            if fb_a >= 0 and fb_score >= self.min_fallback_ig_per_cost:
                return PolicyChoice(
                    stop=False,
                    action_idx=fb_a,
                    metadata={"mode": "ig_fallback", "ig_per_cost": fb_score, "terminal_risk": risk},
                )

        return PolicyChoice(
            stop=True,
            decision=make_terminal_decision(state.belief, self.loss_matrix),
            metadata={"reason": "non_positive_net_evsi", "terminal_risk": risk},
        )


class EC2Policy:
    """P3_EC2: Cost-aware Equivalence-Class Edge Cut (Golovin, Krause & Ray 2010).

    Constructs weighted edges ONLY between hypotheses that map to DIFFERENT optimal
    terminal decisions (e.g., ignores healthy-vs-healthy pairs, focuses on separating
    faults from healthy and from each other), weighted by symmetric confusion loss.
    """

    def __init__(
        self,
        channel: ObservationChannel,
        loss_matrix: LossMatrix,
        *,
        risk_threshold: float = 0.5,
        min_edge_cut_per_cost: float = 0.02,
        max_steps: int | None = None,
        policy_id: str = "P3_EC2",
    ) -> None:
        self.policy_id = policy_id
        self.channel = channel
        self.loss_matrix = loss_matrix
        self.risk_threshold = risk_threshold
        self.min_edge_cut_per_cost = min_edge_cut_per_cost
        self.max_steps = max_steps

        L = loss_matrix.as_array()
        classes = build_equivalence_classes(loss_matrix)
        M = channel.num_states
        # Precompute symmetric cross-class weight matrix W[i, j] > 0 iff class(i) != class(j)
        W = np.zeros((M, M), dtype=np.float64)
        for i in range(M):
            for j in range(i + 1, M):
                if classes[i] != classes[j]:
                    # Weight by average mutual misclassification loss
                    sym_loss = 0.5 * (L[classes[i], j] + L[classes[j], i])
                    W[i, j] = sym_loss
                    W[j, i] = sym_loss
        self._edge_weights = W

    def cross_class_potential(self, belief: np.ndarray) -> float:
        """Total remaining cross-class weighted edge mass sum_{i<j} b(i) b(j) W[i, j]."""
        return float(0.5 * (belief @ self._edge_weights @ belief))

    def expected_edge_cut(self, belief: np.ndarray, action_idx: int) -> float:
        """Vectorized expected reduction in cross-class potential Phi(b) - E_Y[Phi(b^{a, Y})]."""
        phi_now = float(0.5 * (belief @ self._edge_weights @ belief))
        if phi_now <= 1e-12:
            return 0.0
        k_y = len(self.channel.action_specs[action_idx].outcome_alphabet)
        # P: (M, k_y); unnorm: (M, k_y) where col y is b * P(.|f, a)
        P = self.channel.probs[action_idx, :, :k_y]
        unnorm = belief[:, None] * P
        p_y = unnorm.sum(axis=0)  # (k_y,)
        mask = p_y > 1e-12
        if not np.any(mask):
            return 0.0
        # For each y: p_y * 0.5 * (post^T W post) = 0.5 * (unnorm_y^T W unnorm_y) / p_y
        U = unnorm[:, mask]  # (M, k_active)
        WU = self._edge_weights @ U  # (M, k_active)
        quad = np.sum(U * WU, axis=0)  # (k_active,)
        exp_phi = float(0.5 * np.sum(quad / p_y[mask]))
        return max(0.0, phi_now - exp_phi)

    def select(self, state: PlannerState) -> PolicyChoice:
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        if risk <= self.risk_threshold:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "risk_threshold", "terminal_risk": risk},
            )
        allowed = admissible_actions(state, self.channel.action_specs, max_steps=self.max_steps)
        if not allowed:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "no_admissible_actions", "terminal_risk": risk},
            )

        best_a = -1
        best_score = -1.0
        best_cut = 0.0
        for a_idx in allowed:
            cost = self.channel.action_specs[a_idx].nominal_cost
            if cost >= risk:
                continue
            cut = self.expected_edge_cut(state.belief, a_idx)
            score = cut / cost
            if score > best_score:
                best_score = score
                best_a = a_idx
                best_cut = cut

        if best_a < 0 or best_score < self.min_edge_cut_per_cost:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"reason": "min_edge_cut", "best_score": best_score, "terminal_risk": risk},
            )
        return PolicyChoice(
            stop=False,
            action_idx=best_a,
            metadata={"edge_cut": best_cut, "cut_per_cost": best_score, "terminal_risk": risk},
        )


class AxiomRolloutPolicy:
    """P4_AXIOM_ROLLOUT: Decision-theoretic depth-k Bellman lookahead with rollout leaf value.

    Evaluates top-beam candidate actions via exact expectiminimax Bellman backups to depth k,
    using a fast base policy (EC2 by default) to estimate continuation value at the search frontier.
    """

    def __init__(
        self,
        channel: ObservationChannel,
        loss_matrix: LossMatrix,
        *,
        lookahead_depth: int = 2,
        beam_width: int = 6,
        rollout_max_steps: int = 2,
        branch_prob_floor: float = 0.01,
        max_steps: int | None = None,
        policy_id: str = "P4_AXIOM_ROLLOUT",
    ) -> None:
        self.policy_id = policy_id
        self.channel = channel
        self.loss_matrix = loss_matrix
        self.lookahead_depth = lookahead_depth
        self.beam_width = beam_width
        self.rollout_max_steps = rollout_max_steps
        self.branch_prob_floor = branch_prob_floor
        self.max_steps = max_steps
        self._ec2 = EC2Policy(channel, loss_matrix, risk_threshold=0.05, min_edge_cut_per_cost=0.01)
        self._rollout_cache: dict[tuple[bytes, tuple[int, ...], int], float] = {}
        self._bellman_cache: dict[tuple[bytes, tuple[int, ...], int, int], tuple[float, int | None]] = {}

    def _candidate_beam(self, state: PlannerState, allowed: list[int]) -> list[int]:
        if len(allowed) <= self.beam_width:
            return allowed
        scored = []
        for a_idx in allowed:
            cost = self.channel.action_specs[a_idx].nominal_cost
            cut = self._ec2.expected_edge_cut(state.belief, a_idx)
            scored.append((cut / cost, a_idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for _, a in scored[: self.beam_width]]

    def _rollout_value(self, state: PlannerState, remaining_rollout: int) -> float:
        """Memoized expected cost under EC2 rollout (prunes negligible tail branches to R(post))."""
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        if remaining_rollout <= 0 or risk <= 0.05:
            return risk
        key = (np.round(state.belief, 5).tobytes(), state.action_counts, remaining_rollout)
        cached = self._rollout_cache.get(key)
        if cached is not None:
            return cached
        choice = self._ec2.select(state)
        if choice.stop or choice.action_idx is None:
            self._rollout_cache[key] = risk
            return risk
        a_idx = choice.action_idx
        cost = self.channel.action_specs[a_idx].nominal_cost
        if cost >= risk:
            self._rollout_cache[key] = risk
            return risk
        next_counts = list(state.action_counts)
        next_counts[a_idx] += 1
        next_counts_t = tuple(next_counts)
        k_y = len(self.channel.action_specs[a_idx].outcome_alphabet)
        exp_val = cost
        for y_idx in range(k_y):
            post, p_y = self.channel.bayes_update(state.belief, a_idx, y_idx)
            if p_y <= 1e-12:
                continue
            if p_y < self.branch_prob_floor:
                r_tail, _, _ = self.loss_matrix.terminal_risk(post)
                exp_val += p_y * r_tail
                continue
            next_state = PlannerState(
                belief=post,
                action_counts=next_counts_t,
                remaining_budget=state.remaining_budget - cost,
                steps_taken=state.steps_taken + 1,
            )
            exp_val += p_y * self._rollout_value(next_state, remaining_rollout - 1)
        val = min(risk, exp_val)
        self._rollout_cache[key] = val
        return val

    def _bellman_value(self, state: PlannerState, depth: int) -> tuple[float, int | None]:
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        if depth <= 0 or risk <= 1e-6:
            val = self._rollout_value(state, self.rollout_max_steps) if self.rollout_max_steps > 0 else risk
            return min(risk, val), None

        allowed = admissible_actions(state, self.channel.action_specs, max_steps=self.max_steps)
        if not allowed:
            return risk, None

        b_key = (
            np.round(state.belief, 5).tobytes(),
            state.action_counts,
            round(state.remaining_budget * 100),
            depth,
        )
        cached_b = self._bellman_cache.get(b_key)
        if cached_b is not None:
            return cached_b

        best_val = risk
        best_action: int | None = None
        for a_idx in self._candidate_beam(state, allowed):
            cost = self.channel.action_specs[a_idx].nominal_cost
            if cost >= best_val:
                continue
            next_counts = list(state.action_counts)
            next_counts[a_idx] += 1
            next_counts_t = tuple(next_counts)
            k_y = len(self.channel.action_specs[a_idx].outcome_alphabet)
            q_val = cost
            for y_idx in range(k_y):
                post, p_y = self.channel.bayes_update(state.belief, a_idx, y_idx)
                if p_y <= 1e-12:
                    continue
                if p_y < self.branch_prob_floor:
                    r_tail, _, _ = self.loss_matrix.terminal_risk(post)
                    q_val += p_y * r_tail
                    continue
                next_state = PlannerState(
                    belief=post,
                    action_counts=next_counts_t,
                    remaining_budget=state.remaining_budget - cost,
                    steps_taken=state.steps_taken + 1,
                )
                child_val, _ = self._bellman_value(next_state, depth - 1)
                q_val += p_y * child_val
                if q_val >= best_val:
                    break
            if q_val < best_val:
                best_val = q_val
                best_action = a_idx
        res = (best_val, best_action)
        self._bellman_cache[b_key] = res
        return res

    def select(self, state: PlannerState) -> PolicyChoice:
        if len(self._rollout_cache) > 50_000:
            self._rollout_cache.clear()
        if len(self._bellman_cache) > 50_000:
            self._bellman_cache.clear()
        risk, _, _ = self.loss_matrix.terminal_risk(state.belief)
        val, best_action = self._bellman_value(state, self.lookahead_depth)
        if best_action is None:
            return PolicyChoice(
                stop=True,
                decision=make_terminal_decision(state.belief, self.loss_matrix),
                metadata={"bellman_value": val, "terminal_risk": risk},
            )
        return PolicyChoice(
            stop=False,
            action_idx=best_action,
            metadata={"bellman_value": val, "terminal_risk": risk, "expected_savings": risk - val},
        )
