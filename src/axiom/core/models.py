"""Core domain models for Project AXIOM.

Defines typed schemas for:
- Fault states and symptom clusters
- Experimental actions (with deterministic vs. repeatable semantics)
- Dual cost accounting (compute execution cost separated from agent inference cost)
- Structured observations and discretized channel outcomes
- Belief states, terminal decisions, asymmetric loss matrices, and evidence ledgers
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class HierarchyLevel(str, Enum):
    L0 = "L0"  # Individual mathematical operation
    L1 = "L1"  # Custom kernel forward / backward
    L2 = "L2"  # Single transformer block
    L3 = "L3"  # Complete single-GPU training step / checkpoint / compile
    L4 = "L4"  # Multi-GPU distributed training segment (DDP / NCCL)


class TargetBackend(str, Enum):
    MAC_CPU_FP64 = "mac_cpu_fp64"
    MAC_MPS = "mac_mps"
    LINUX_CPU_FP64 = "linux_cpu_fp64"
    CUDA_GPU0 = "cuda_gpu0"
    CUDA_DDP2 = "cuda_ddp2"
    CROSS_BACKEND = "cross_backend"


class Repeatability(str, Enum):
    ONCE = "once"            # Deterministic on fixed inputs; repeating adds zero info
    REPEATABLE = "repeatable"  # Stochastic / resampled; repeating yields new conditionally indep. draw


class FaultCluster(str, Enum):
    HEALTHY = "healthy"
    NUMERICAL = "numerical"
    STATE_BACKWARD = "state_backward"
    COMPILER_ASYNC = "compiler_async"
    DISTRIBUTED_PERF = "distributed_perf"


class FaultSeverity(str, Enum):
    HEALTHY = "healthy"
    CRITICAL_CORRECTNESS = "critical_correctness"
    PERFORMANCE_RESOURCE = "performance_resource"


class OutcomeSymbol(str, Enum):
    PASS = "PASS"
    BORDERLINE = "BORDERLINE"
    FAIL = "FAIL"
    ERROR = "ERROR"


DEFAULT_OUTCOME_ALPHABET: tuple[str, ...] = (
    OutcomeSymbol.PASS.value,
    OutcomeSymbol.BORDERLINE.value,
    OutcomeSymbol.FAIL.value,
    OutcomeSymbol.ERROR.value,
)


class ShadowRates(BaseModel):
    """Frozen reference shadow rates (USD/hour) for normalizing local compute into economic cost."""

    rtx4090_gpu_hr_usd: float = 1.50
    mps_gpu_hr_usd: float = 0.50
    cpu_core_hr_usd: float = 0.10
    wall_time_opportunity_hr_usd: float = 0.25


DEFAULT_SHADOW_RATES = ShadowRates()


class ExecutionCost(BaseModel):
    """Measured physical execution cost of running a single experimental action."""

    wall_seconds: float = Field(ge=0.0)
    gpu_seconds: float = Field(default=0.0, ge=0.0)
    gpu_count: int = Field(default=0, ge=0)
    mps_seconds: float = Field(default=0.0, ge=0.0)
    cpu_seconds: float = Field(default=0.0, ge=0.0)
    compile_seconds: float = Field(default=0.0, ge=0.0)
    transfer_seconds: float = Field(default=0.0, ge=0.0)
    shadow_usd: float = Field(default=0.0, ge=0.0)

    @classmethod
    def from_measurements(
        cls,
        *,
        wall_seconds: float,
        gpu_seconds: float = 0.0,
        gpu_count: int = 0,
        mps_seconds: float = 0.0,
        cpu_seconds: float = 0.0,
        compile_seconds: float = 0.0,
        transfer_seconds: float = 0.0,
        rates: ShadowRates = DEFAULT_SHADOW_RATES,
    ) -> ExecutionCost:
        shadow = (
            (gpu_seconds / 3600.0) * rates.rtx4090_gpu_hr_usd
            + (mps_seconds / 3600.0) * rates.mps_gpu_hr_usd
            + (cpu_seconds / 3600.0) * rates.cpu_core_hr_usd
            + (wall_seconds / 3600.0) * rates.wall_time_opportunity_hr_usd
        )
        return cls(
            wall_seconds=wall_seconds,
            gpu_seconds=gpu_seconds,
            gpu_count=gpu_count,
            mps_seconds=mps_seconds,
            cpu_seconds=cpu_seconds,
            compile_seconds=compile_seconds,
            transfer_seconds=transfer_seconds,
            shadow_usd=shadow,
        )


class InferenceCost(BaseModel):
    """Measured agent / planner decision overhead, strictly separated from execution cost."""

    planner_cpu_seconds: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    api_latency_seconds: float = Field(default=0.0, ge=0.0)
    api_usd: float = Field(default=0.0, ge=0.0)


class FaultStateSpec(BaseModel):
    """Metadata for a single latent state in F (used by benchmark config & grading, never leaked to agents)."""

    state_id: str
    name: str
    cluster: FaultCluster
    severity: FaultSeverity
    description: str
    visible_levels: tuple[HierarchyLevel, ...]
    stochastic: bool = False

    @property
    def is_healthy(self) -> bool:
        return self.severity == FaultSeverity.HEALTHY


class ActionSpec(BaseModel):
    """Metadata for a single diagnostic action in A."""

    action_id: str
    name: str
    level: HierarchyLevel
    target: TargetBackend
    repeatability: Repeatability
    max_repeats: int = Field(default=1, ge=1)
    nominal_cost: float = Field(gt=0.0, description="Planning cost in normalized economic units")
    description: str
    outcome_alphabet: tuple[str, ...] = DEFAULT_OUTCOME_ALPHABET


class Observation(BaseModel):
    """Sanitized observation returned by the independent oracle (zero ground-truth leakage)."""

    case_id: str
    action_id: str
    repeat_index: int = Field(default=0, ge=0)
    symbol: str
    metrics: dict[str, float] = Field(default_factory=dict)
    execution_cost: ExecutionCost
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    notes: str = ""


class TerminalDecision(BaseModel):
    """Stopping decision chosen by a policy or agent."""

    decision_id: str  # "ACCEPT", "ESCALATE", or "DIAGNOSE:<state_id>"
    predicted_state: str | None = None
    expected_risk: float
    posterior_confidence: float


class InvestigationStep(BaseModel):
    """Single step in an auditable evidence ledger."""

    step_index: int
    action_id: str
    observation: Observation
    inference_cost: InferenceCost = Field(default_factory=InferenceCost)
    belief_before: list[float]
    belief_after: list[float]
    log_marginal_likelihood_delta: float = 0.0
    policy_metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceLedger(BaseModel):
    """Complete auditable trace of a single blinded investigation episode."""

    case_id: str
    policy_id: str
    state_ids: list[str]
    prior: list[float]
    steps: list[InvestigationStep] = Field(default_factory=list)
    decision: TerminalDecision | None = None
    ood_flagged: bool = False
    cumulative_log_marginal_likelihood: float = 0.0

    @property
    def total_execution_shadow_usd(self) -> float:
        return sum(s.observation.execution_cost.shadow_usd for s in self.steps)

    @property
    def total_wall_seconds(self) -> float:
        return sum(s.observation.execution_cost.wall_seconds for s in self.steps)

    @property
    def total_gpu_seconds(self) -> float:
        return sum(s.observation.execution_cost.gpu_seconds for s in self.steps)

    @property
    def total_inference_usd(self) -> float:
        return sum(s.inference_cost.api_usd for s in self.steps)

    @property
    def total_economic_usd(self) -> float:
        return self.total_execution_shadow_usd + self.total_inference_usd


class LossMatrix(BaseModel):
    """Asymmetric terminal loss matrix L(d, f) with shape (|D|, |F|)."""

    decision_ids: list[str]
    state_ids: list[str]
    matrix: list[list[float]]  # rows = decisions, cols = states

    def as_array(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=np.float64)

    def terminal_risk(self, belief: np.ndarray) -> tuple[float, int, str]:
        """Compute R(b) = min_d sum_f b(f) L(d, f) and return (risk, decision_idx, decision_id)."""
        L = self.as_array()
        expected_losses = L @ belief
        best_idx = int(np.argmin(expected_losses))
        return float(expected_losses[best_idx]), best_idx, self.decision_ids[best_idx]

    def loss(self, decision_id: str, true_state_id: str) -> float:
        d_idx = self.decision_ids.index(decision_id)
        f_idx = self.state_ids.index(true_state_id)
        return float(self.matrix[d_idx][f_idx])
