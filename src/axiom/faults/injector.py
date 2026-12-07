"""ISOLATED AND BLINDED fault injection harness for all 16 benchmark states (F00-F15).

SECURITY / BLINDING BOUNDARY:
- Never import this module from axiom.planner or axiom.agents.
- Static AST tests in tests/test_smoke.py enforce this boundary automatically.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class InjectedFaultConfig:
    """Concrete mechanical parameters injected into the execution harness for a latent state."""

    state_id: str
    force_fp16_accum: bool = False
    triton_tile_bug: bool = False
    softmax_scale_exponent: float = 0.5
    causal_mask_offset: int = 0
    backward_only_bug: bool = False
    silent_grad_corrupt_rate: float = 0.0
    inductor_only_bug: bool = False
    async_race_prob: float = 0.0
    benign_precision_mode: bool = False
    benign_perf_jitter: bool = False
    optimizer_state_corrupt: bool = False
    checkpoint_restore_drift: bool = False
    recompile_storm: bool = False
    ddp_allreduce_defect: bool = False
    straggler_and_mem_leak: bool = False


FAULT_TABLE: dict[str, InjectedFaultConfig] = {
    # Cluster 0: Healthy controls
    "F00": InjectedFaultConfig(state_id="F00"),
    "F01": InjectedFaultConfig(state_id="F01", benign_precision_mode=True),
    "F02": InjectedFaultConfig(state_id="F02", benign_perf_jitter=True),
    # Cluster 1: Silent numerical & kernel precision faults
    "F03": InjectedFaultConfig(state_id="F03", silent_grad_corrupt_rate=0.015),
    "F04": InjectedFaultConfig(state_id="F04", force_fp16_accum=True),
    "F05": InjectedFaultConfig(state_id="F05", triton_tile_bug=True),
    "F06": InjectedFaultConfig(state_id="F06", softmax_scale_exponent=0.62),
    # Cluster 2: Forward-clean / backward & state faults
    "F07": InjectedFaultConfig(state_id="F07", causal_mask_offset=1),
    "F08": InjectedFaultConfig(state_id="F08", backward_only_bug=True),
    "F09": InjectedFaultConfig(state_id="F09", optimizer_state_corrupt=True),
    "F10": InjectedFaultConfig(state_id="F10", checkpoint_restore_drift=True),
    # Cluster 3: Compiler & async faults
    "F11": InjectedFaultConfig(state_id="F11", inductor_only_bug=True),
    "F12": InjectedFaultConfig(state_id="F12", async_race_prob=0.45),
    "F13": InjectedFaultConfig(state_id="F13", recompile_storm=True),
    # Cluster 4: Multi-GPU & resource faults
    "F14": InjectedFaultConfig(state_id="F14", ddp_allreduce_defect=True),
    "F15": InjectedFaultConfig(state_id="F15", straggler_and_mem_leak=True),
}


def get_fault_config(state_id: str) -> InjectedFaultConfig:
    if state_id not in FAULT_TABLE:
        raise KeyError(f"Unknown fault state_id: {state_id}")
    return FAULT_TABLE[state_id]


def apply_silent_grad_corruption(
    model: torch.nn.Module,
    *,
    rate: float,
    seed: int,
) -> None:
    """Corrupt a small deterministic fraction of gradient elements in block 0 fc2 (F03)."""
    if rate <= 0.0:
        return
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    for name, param in model.named_parameters():
        if "blocks.0.fc2" in name and param.grad is not None:
            g = param.grad
            flat = g.reshape(-1)
            n_corrupt = max(1, int(flat.numel() * rate))
            idx = torch.randperm(flat.numel(), generator=gen)[:n_corrupt].to(g.device)
            # Flip sign and scale moderately so step-1 loss still looks plausible
            flat[idx] = -flat[idx] * 8.0 + 0.05
            break


def apply_optimizer_state_corruption(optimizer: torch.optim.Optimizer) -> None:
    """Silently perturb AdamW second-moment buffer exp_avg_sq on a subset of params (F09)."""
    for group in optimizer.param_groups:
        for i, p in enumerate(group["params"]):
            if i % 3 == 0 and p in optimizer.state:
                st = optimizer.state[p]
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"].mul_(0.01)


class BlindedCaseRegistry:
    """Maps opaque randomized case_ids to hidden InjectedFaultConfigs (runner-side only)."""

    def __init__(self) -> None:
        self._cases: dict[str, InjectedFaultConfig] = {}

    def register_case(self, state_id: str) -> str:
        case_id = f"case_{uuid.uuid4().hex[:12]}"
        self._cases[case_id] = get_fault_config(state_id)
        return case_id

    def resolve(self, case_id: str) -> InjectedFaultConfig:
        if case_id not in self._cases:
            raise KeyError(f"Unknown case_id: {case_id}")
        return self._cases[case_id]

    def reveal_ground_truth(self, case_id: str) -> str:
        return self.resolve(case_id).state_id
