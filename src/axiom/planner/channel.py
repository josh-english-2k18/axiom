"""Empirical observation channel P(Y | F, A, E), Bayesian updates, and information-theoretic diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import minimize_scalar

from axiom.core.models import ActionSpec


class ChannelDiagnostics(BaseModel):
    """Information-theoretic audit of a calibrated observation channel."""

    num_states: int
    num_actions: int
    min_pairwise_chernoff: float
    unidentifiable_pairs: list[tuple[str, str, float]] = Field(default_factory=list)
    dominated_actions: list[tuple[str, str]] = Field(default_factory=list)
    best_action_per_pair: dict[str, str] = Field(default_factory=dict)


class ObservationChannel:
    """Discrete observation channel P(Y | F, A) with Jeffreys smoothing and diagnostics.

    Tensor layout:
        probs[a_idx, f_idx, y_idx] = P(Y = y_idx | F = f_idx, A = a_idx)
    All actions share a padded outcome axis of size max_outcomes (unused entries are 0.0).
    """

    def __init__(
        self,
        *,
        state_ids: list[str],
        action_specs: list[ActionSpec],
        probs: np.ndarray,
        counts: np.ndarray | None = None,
        alpha: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.state_ids = list(state_ids)
        self.action_specs = list(action_specs)
        self.probs = np.asarray(probs, dtype=np.float64)
        self.counts = None if counts is None else np.asarray(counts, dtype=np.float64)
        self.alpha = float(alpha)
        self.metadata = dict(metadata or {})

        num_a, num_f, num_y = self.probs.shape
        if num_a != len(self.action_specs):
            raise ValueError(f"Expected {len(self.action_specs)} actions, got {num_a}")
        if num_f != len(self.state_ids):
            raise ValueError(f"Expected {len(self.state_ids)} states, got {num_f}")
        if num_y < 2:
            raise ValueError("Outcome alphabet must have at least 2 symbols")

        # Validate probability normalization on active alphabet slice per action
        for a_idx, spec in enumerate(self.action_specs):
            k_y = len(spec.outcome_alphabet)
            row_sums = self.probs[a_idx, :, :k_y].sum(axis=-1)
            if not np.allclose(row_sums, 1.0, atol=1e-6):
                raise ValueError(f"Channel probabilities for {spec.action_id} do not sum to 1")
            if np.any(self.probs[a_idx, :, :k_y] < 0.0):
                raise ValueError(f"Negative probability in channel for {spec.action_id}")

        self.state_to_idx = {sid: i for i, sid in enumerate(self.state_ids)}
        self.action_to_idx = {spec.action_id: i for i, spec in enumerate(self.action_specs)}

    @property
    def num_states(self) -> int:
        return len(self.state_ids)

    @property
    def num_actions(self) -> int:
        return len(self.action_specs)

    @classmethod
    def from_counts(
        cls,
        *,
        state_ids: list[str],
        action_specs: list[ActionSpec],
        counts: np.ndarray,
        alpha: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> ObservationChannel:
        """Build a Jeffreys/Dirichlet-smoothed channel from empirical counts (K, M, O)."""
        counts_arr = np.asarray(counts, dtype=np.float64)
        num_a, num_f, max_o = counts_arr.shape
        probs = np.zeros((num_a, num_f, max_o), dtype=np.float64)
        for a_idx, spec in enumerate(action_specs):
            k_y = len(spec.outcome_alphabet)
            smoothed = counts_arr[a_idx, :, :k_y] + alpha
            probs[a_idx, :, :k_y] = smoothed / smoothed.sum(axis=-1, keepdims=True)
        return cls(
            state_ids=state_ids,
            action_specs=action_specs,
            probs=probs,
            counts=counts_arr,
            alpha=alpha,
            metadata=metadata,
        )

    def outcome_distribution(self, belief: np.ndarray, action_idx: int) -> np.ndarray:
        """Compute marginal predictive distribution P(Y = y | b, a) over active outcomes."""
        k_y = len(self.action_specs[action_idx].outcome_alphabet)
        return belief @ self.probs[action_idx, :, :k_y]

    def bayes_update(
        self, belief: np.ndarray, action_idx: int, outcome_idx: int
    ) -> tuple[np.ndarray, float]:
        """Return (posterior belief b^{a,y}, marginal likelihood P(y | b, a))."""
        likelihood = self.probs[action_idx, :, outcome_idx]
        unnorm = belief * likelihood
        marginal = float(unnorm.sum())
        if marginal <= 0.0:
            # Degenerate zero-probability event: fall back to unchanged belief with 0 marginal
            return belief.copy(), 0.0
        return unnorm / marginal, marginal

    def expected_information_gain(self, belief: np.ndarray, action_idx: int) -> float:
        """Compute exact Shannon mutual information I(F; Y | b, a) in nats."""
        k_y = len(self.action_specs[action_idx].outcome_alphabet)
        p_y_given_f = self.probs[action_idx, :, :k_y]  # (M, k_y)
        p_y = belief @ p_y_given_f  # (k_y,)

        # I(F; Y) = sum_f b(f) sum_y P(y|f) log(P(y|f) / P(y))
        mi = 0.0
        for f_idx in range(self.num_states):
            bf = belief[f_idx]
            if bf <= 0.0:
                continue
            row = p_y_given_f[f_idx]
            mask = (row > 0.0) & (p_y > 0.0)
            if np.any(mask):
                mi += float(bf * np.sum(row[mask] * np.log(row[mask] / p_y[mask])))
        return max(0.0, mi)

    def pairwise_kl(self, action_idx: int) -> np.ndarray:
        """Compute M x M matrix D_KL(P(.|f_i, a) || P(.|f_j, a)) in nats."""
        k_y = len(self.action_specs[action_idx].outcome_alphabet)
        P = self.probs[action_idx, :, :k_y]
        M = self.num_states
        kl = np.zeros((M, M), dtype=np.float64)
        eps = 1e-15
        for i in range(M):
            pi = P[i]
            mask = pi > 0.0
            for j in range(M):
                if i == j:
                    continue
                pj = np.clip(P[j], eps, 1.0)
                kl[i, j] = float(np.sum(pi[mask] * np.log(pi[mask] / pj[mask])))
        return kl

    @staticmethod
    def chernoff_information(p: np.ndarray, q: np.ndarray) -> float:
        """Exact Chernoff information C(p, q) = -min_{lam in [0,1]} log sum_y p_y^lam q_y^(1-lam)."""
        p = np.asarray(p, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        if np.allclose(p, q, atol=1e-12):
            return 0.0

        def objective(lam: float) -> float:
            # Handle 0^0 safely: term is 0 whenever either p_y==0 or q_y==0 for lam in (0, 1)
            mask = (p > 0.0) & (q > 0.0)
            if not np.any(mask):
                return 0.0
            return float(np.sum((p[mask] ** lam) * (q[mask] ** (1.0 - lam))))

        res = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded")
        val = max(float(res.fun), 1e-300)
        return max(0.0, float(-np.log(val)))

    def pairwise_chernoff(self, action_idx: int) -> np.ndarray:
        """Compute symmetric M x M matrix of Chernoff information C(f_i, f_j; a)."""
        k_y = len(self.action_specs[action_idx].outcome_alphabet)
        P = self.probs[action_idx, :, :k_y]
        M = self.num_states
        C = np.zeros((M, M), dtype=np.float64)
        for i in range(M):
            for j in range(i + 1, M):
                c_ij = self.chernoff_information(P[i], P[j])
                C[i, j] = c_ij
                C[j, i] = c_ij
        return C

    def diagnostics(
        self,
        *,
        unidentifiable_threshold: float = 0.05,
        healthy_state_ids: set[str] | None = None,
    ) -> ChannelDiagnostics:
        """Audit pairwise identifiability and cost-dominated actions across the channel."""
        M = self.num_states
        K = self.num_actions
        chernoff_all = np.stack([self.pairwise_chernoff(a) for a in range(K)], axis=0)  # (K, M, M)

        unidentifiable: list[tuple[str, str, float]] = []
        best_action_per_pair: dict[str, str] = {}
        min_pair_c = float("inf")
        healthy_set = healthy_state_ids or set()

        for i in range(M):
            for j in range(i + 1, M):
                # Skip healthy-vs-healthy pairs if caller treats them as same decision class
                if self.state_ids[i] in healthy_set and self.state_ids[j] in healthy_set:
                    continue
                vals = chernoff_all[:, i, j]
                best_a = int(np.argmax(vals))
                max_c = float(vals[best_a])
                min_pair_c = min(min_pair_c, max_c)
                pair_key = f"{self.state_ids[i]}:{self.state_ids[j]}"
                best_action_per_pair[pair_key] = self.action_specs[best_a].action_id
                if max_c < unidentifiable_threshold:
                    unidentifiable.append((self.state_ids[i], self.state_ids[j], max_c))

        # Action a' is empirically cost-dominated by a if c(a) <= c(a') and C(a) >= C(a') everywhere
        # (with strict advantage on cost or at least one pair) and same/better repeatability.
        dominated: list[tuple[str, str]] = []
        for a_prime in range(K):
            spec_p = self.action_specs[a_prime]
            for a in range(K):
                if a == a_prime:
                    continue
                spec_a = self.action_specs[a]
                if spec_a.nominal_cost <= spec_p.nominal_cost and np.all(
                    chernoff_all[a] >= chernoff_all[a_prime] - 1e-9
                ):
                    strictly_better = (
                        spec_a.nominal_cost < spec_p.nominal_cost
                        or np.any(chernoff_all[a] > chernoff_all[a_prime] + 1e-6)
                    )
                    if strictly_better and spec_a.max_repeats >= spec_p.max_repeats:
                        dominated.append((spec_p.action_id, spec_a.action_id))
                        break

        return ChannelDiagnostics(
            num_states=M,
            num_actions=K,
            min_pairwise_chernoff=0.0 if min_pair_c == float("inf") else min_pair_c,
            unidentifiable_pairs=unidentifiable,
            dominated_actions=dominated,
            best_action_per_pair=best_action_per_pair,
        )

    def ood_surprise_score(
        self, history: list[tuple[int, int]], prior: np.ndarray | None = None
    ) -> tuple[float, float]:
        """Compute cumulative log marginal likelihood and posterior predictive p-value proxy.

        Returns:
            (log_marginal_likelihood, min_max_state_likelihood):
            If log_marginal_likelihood is far below the expected entropy of every f in F,
            the observed sequence is poorly explained by the closed-world hypothesis set.
        """
        if not history:
            return 0.0, 1.0
        b = np.full(self.num_states, 1.0 / self.num_states) if prior is None else prior.copy()
        log_ml = 0.0
        log_lik_per_state = np.zeros(self.num_states, dtype=np.float64)
        for a_idx, y_idx in history:
            p_y_given_f = np.clip(self.probs[a_idx, :, y_idx], 1e-300, 1.0)
            log_lik_per_state += np.log(p_y_given_f)
            b, marginal = self.bayes_update(b, a_idx, y_idx)
            log_ml += float(np.log(max(marginal, 1e-300)))
        best_state_prob = float(np.exp(np.max(log_lik_per_state)))
        return log_ml, best_state_prob

    def save_json(self, path: str | Path) -> None:
        payload = {
            "state_ids": self.state_ids,
            "action_specs": [s.model_dump(mode="json") for s in self.action_specs],
            "probs": self.probs.tolist(),
            "counts": None if self.counts is None else self.counts.tolist(),
            "alpha": self.alpha,
            "metadata": self.metadata,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> ObservationChannel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        action_specs = [ActionSpec.model_validate(d) for d in payload["action_specs"]]
        return cls(
            state_ids=payload["state_ids"],
            action_specs=action_specs,
            probs=np.asarray(payload["probs"], dtype=np.float64),
            counts=None if payload.get("counts") is None else np.asarray(payload["counts"], dtype=np.float64),
            alpha=float(payload.get("alpha", 0.5)),
            metadata=payload.get("metadata", {}),
        )
