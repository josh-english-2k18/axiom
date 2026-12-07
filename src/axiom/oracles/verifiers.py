"""Five independent verification oracles for Project AXIOM.

Agents are never the final arbiters of correctness. Every observation symbol and
numerical metric is computed deterministically by these protected contracts:
1. AnalyticalOracle   — exact mathematical invariants (normalization, finiteness)
2. ReferenceFP64Oracle — relative L2 error, max abs error, cosine similarity vs FP64
3. DifferentialOracle — cross-backend (MPS vs CUDA), eager vs Inductor, rank parity
4. MetamorphicOracle  — causal mask leakage, scaling homogeneity, checkpoint resume
5. StatisticalOracle  — compile counters, VRAM growth slope, rank skew, loss envelope
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from axiom.core.models import OutcomeSymbol


@dataclass(frozen=True)
class NumericalEnvelope:
    """Calibrated pass / borderline / fail thresholds for numerical metrics."""

    rel_l2_pass: float = 5e-3
    rel_l2_fail: float = 3e-2
    max_abs_pass: float = 2e-2
    max_abs_fail: float = 1e-1
    cosine_pass: float = 0.999
    cosine_fail: float = 0.985


DEFAULT_FP32_ENVELOPE = NumericalEnvelope(
    rel_l2_pass=1e-4,
    rel_l2_fail=5e-3,
    max_abs_pass=5e-4,
    max_abs_fail=2e-2,
    cosine_pass=0.9999,
    cosine_fail=0.995,
)

DEFAULT_MIXED_PRECISION_ENVELOPE = NumericalEnvelope(
    rel_l2_pass=1.5e-2,
    rel_l2_fail=5e-2,
    max_abs_pass=5e-2,
    max_abs_fail=2e-1,
    cosine_pass=0.998,
    cosine_fail=0.985,
)


def compute_tensor_metrics(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute core numerical agreement metrics in FP64 on CPU."""
    a = actual.detach().to(device="cpu").to(dtype=torch.float64).reshape(-1)
    r = reference.detach().to(device="cpu").to(dtype=torch.float64).reshape(-1)
    has_nan_inf = float(not (torch.isfinite(a).all().item() and torch.isfinite(r).all().item()))
    if has_nan_inf > 0.0:
        return {
            "has_nan_inf": 1.0,
            "rel_l2": float("inf"),
            "max_abs": float("inf"),
            "cosine_sim": 0.0,
            "outlier_frac": 1.0,
        }
    diff = a - r
    rel_l2 = float(torch.linalg.vector_norm(diff).item() / (torch.linalg.vector_norm(r).item() + eps))
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    denom = float(torch.linalg.vector_norm(a).item() * torch.linalg.vector_norm(r).item())
    cosine = float(torch.dot(a, r).item() / (denom + eps)) if denom > 0.0 else 1.0
    # Sparse outlier fraction: fraction of elements exceeding 10x median abs error (and > 1e-4)
    abs_diff = diff.abs()
    med = float(abs_diff.median().item()) if abs_diff.numel() > 0 else 0.0
    thresh = max(10.0 * med, 1e-4)
    outlier_frac = float((abs_diff > thresh).float().mean().item()) if abs_diff.numel() > 0 else 0.0
    return {
        "has_nan_inf": 0.0,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "cosine_sim": cosine,
        "outlier_frac": outlier_frac,
    }


def grade_numerical(
    metrics: dict[str, float],
    envelope: NumericalEnvelope = DEFAULT_MIXED_PRECISION_ENVELOPE,
) -> OutcomeSymbol:
    """Map numerical agreement metrics into an independent discrete outcome symbol."""
    if metrics.get("has_nan_inf", 0.0) > 0.0:
        return OutcomeSymbol.ERROR
    rel = metrics["rel_l2"]
    mabs = metrics["max_abs"]
    cos = metrics["cosine_sim"]
    if rel > envelope.rel_l2_fail or mabs > envelope.max_abs_fail or cos < envelope.cosine_fail:
        return OutcomeSymbol.FAIL
    if rel > envelope.rel_l2_pass or mabs > envelope.max_abs_pass or cos < envelope.cosine_pass:
        return OutcomeSymbol.BORDERLINE
    return OutcomeSymbol.PASS


def grade_causal_leakage(max_past_delta: float) -> OutcomeSymbol:
    """Metamorphic oracle for causal attention: perturbing future token t+1 must not alter logits <= t."""
    if not torch.isfinite(torch.tensor(max_past_delta)).item():
        return OutcomeSymbol.ERROR
    if max_past_delta > 1e-4:
        return OutcomeSymbol.FAIL
    if max_past_delta > 1e-6:
        return OutcomeSymbol.BORDERLINE
    return OutcomeSymbol.PASS


def grade_scalar_threshold(
    value: float,
    *,
    pass_max: float,
    fail_min: float,
) -> OutcomeSymbol:
    """Generic upper-bounded scalar verifier (e.g., compile count, VRAM slope, timing skew)."""
    if not torch.isfinite(torch.tensor(value)).item():
        return OutcomeSymbol.ERROR
    if value >= fail_min:
        return OutcomeSymbol.FAIL
    if value > pass_max:
        return OutcomeSymbol.BORDERLINE
    return OutcomeSymbol.PASS
