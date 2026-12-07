"""Canonical 16-state x 24-action Project AXIOM benchmark definitions and default loss matrix."""

from __future__ import annotations

from axiom.core.models import (
    ActionSpec,
    FaultCluster,
    FaultSeverity,
    FaultStateSpec,
    HierarchyLevel,
    LossMatrix,
    Repeatability,
    TargetBackend,
)

BENCHMARK_STATES: tuple[FaultStateSpec, ...] = (
    # Cluster 0: Healthy controls (Optimal decision = ACCEPT)
    FaultStateSpec(
        state_id="F00",
        name="healthy_clean",
        cluster=FaultCluster.HEALTHY,
        severity=FaultSeverity.HEALTHY,
        description="Nominal FP32/BF16 execution within calibrated numerical and throughput envelopes.",
        visible_levels=(),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F01",
        name="healthy_precision_var",
        cluster=FaultCluster.HEALTHY,
        severity=FaultSeverity.HEALTHY,
        description="Benign TF32/BF16 or Inductor fusion rounding delta within healthy tolerance.",
        visible_levels=(HierarchyLevel.L0, HierarchyLevel.L2, HierarchyLevel.L3),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F02",
        name="healthy_perf_jitter",
        cluster=FaultCluster.HEALTHY,
        severity=FaultSeverity.HEALTHY,
        description="Transient warmup or ordinary host scheduling jitter without sustained skew or numerical error.",
        visible_levels=(HierarchyLevel.L3, HierarchyLevel.L4),
        stochastic=True,
    ),
    # Cluster 1: Silent numerical & kernel precision faults
    FaultStateSpec(
        state_id="F03",
        name="silent_grad_corrupt",
        cluster=FaultCluster.NUMERICAL,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Sparsely corrupts 0.5-2% of gradient elements in one linear layer during backward.",
        visible_levels=(HierarchyLevel.L2, HierarchyLevel.L3, HierarchyLevel.L4),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F04",
        name="accum_precision_defect",
        cluster=FaultCluster.NUMERICAL,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Forces FP16 intermediate accumulation inside attention/LayerNorm reductions.",
        visible_levels=(HierarchyLevel.L0, HierarchyLevel.L2, HierarchyLevel.L3, HierarchyLevel.L4),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F05",
        name="triton_tile_boundary",
        cluster=FaultCluster.NUMERICAL,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Missing tail-mask guard on final tile in custom Triton kernel (exact on aligned shapes, fails unaligned).",
        visible_levels=(HierarchyLevel.L1, HierarchyLevel.L2, HierarchyLevel.L3),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F06",
        name="softmax_scale_defect",
        cluster=FaultCluster.NUMERICAL,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Incorrect attention logit scaling factor or missing max stabilization on extreme logits.",
        visible_levels=(HierarchyLevel.L0, HierarchyLevel.L2, HierarchyLevel.L3),
        stochastic=False,
    ),
    # Cluster 2: Forward-clean / backward & state faults
    FaultStateSpec(
        state_id="F07",
        name="causal_mask_leak",
        cluster=FaultCluster.STATE_BACKWARD,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Off-by-one causal mask allowing token t to attend to token t+1.",
        visible_levels=(HierarchyLevel.L0, HierarchyLevel.L2, HierarchyLevel.L3),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F08",
        name="backward_only_defect",
        cluster=FaultCluster.STATE_BACKWARD,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Custom autograd backward corrupts weight gradient while forward remains bitwise exact.",
        visible_levels=(HierarchyLevel.L1, HierarchyLevel.L2, HierarchyLevel.L3),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F09",
        name="optimizer_state_corrupt",
        cluster=FaultCluster.STATE_BACKWARD,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="AdamW second-moment buffer corrupted/zeroed on selected parameters.",
        visible_levels=(HierarchyLevel.L3, HierarchyLevel.L4),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F10",
        name="checkpoint_restore_drift",
        cluster=FaultCluster.STATE_BACKWARD,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Checkpoint save/load silently drops optimizer step counter or RNG state.",
        visible_levels=(HierarchyLevel.L3,),
        stochastic=False,
    ),
    # Cluster 3: Compiler & async faults
    FaultStateSpec(
        state_id="F11",
        name="inductor_fusion_bug",
        cluster=FaultCluster.COMPILER_ASYNC,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Numerical bug active only under torch.compile Inductor execution; eager mode is clean.",
        visible_levels=(HierarchyLevel.L2, HierarchyLevel.L3),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F12",
        name="async_stream_race",
        cluster=FaultCluster.COMPILER_ASYNC,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Missing CUDA stream synchronization causing intermittent non-deterministic numerical discrepancies.",
        visible_levels=(HierarchyLevel.L1, HierarchyLevel.L2, HierarchyLevel.L3),
        stochastic=True,
    ),
    FaultStateSpec(
        state_id="F13",
        name="recompile_storm",
        cluster=FaultCluster.COMPILER_ASYNC,
        severity=FaultSeverity.PERFORMANCE_RESOURCE,
        description="Dynamic shape/guard thrashing causing repeated torch.compile recompilations and throughput collapse.",
        visible_levels=(HierarchyLevel.L3, HierarchyLevel.L4),
        stochastic=False,
    ),
    # Cluster 4: Multi-GPU & resource faults
    FaultStateSpec(
        state_id="F14",
        name="ddp_allreduce_defect",
        cluster=FaultCluster.DISTRIBUTED_PERF,
        severity=FaultSeverity.CRITICAL_CORRECTNESS,
        description="Rank-1 gradient contribution silently scaled/dropped during 2-GPU DDP collective sync.",
        visible_levels=(HierarchyLevel.L4,),
        stochastic=False,
    ),
    FaultStateSpec(
        state_id="F15",
        name="straggler_or_mem_leak",
        cluster=FaultCluster.DISTRIBUTED_PERF,
        severity=FaultSeverity.PERFORMANCE_RESOURCE,
        description="Persistent rank-1 stall or retained computation graph causing growing VRAM and ~30% throughput loss.",
        visible_levels=(HierarchyLevel.L3, HierarchyLevel.L4),
        stochastic=True,
    ),
)


# Nominal planning costs (normalized cost units; replaced by empirical costs post-calibration).
# Scaled so L0~0.05-0.12, L1~0.10-0.25, L2~0.35-0.70, L3~1.0-2.0, L4~3.5-6.0
# relative to terminal losses L_esc~8-10, L_FP=15, L_FN_perf=50, L_FN_crit=100.
BENCHMARK_ACTIONS: tuple[ActionSpec, ...] = (
    # L0: Individual ops (ms)
    ActionSpec(
        action_id="A00",
        name="inv_softmax_norm",
        level=HierarchyLevel.L0,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.05,
        description="Analytical softmax normalization and extreme-logit numerical stability invariant.",
    ),
    ActionSpec(
        action_id="A01",
        name="inv_causal_leakage",
        level=HierarchyLevel.L0,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.06,
        description="Metamorphic causal-mask leakage check via future-token perturbation.",
    ),
    ActionSpec(
        action_id="A02",
        name="inv_scaling_linearity",
        level=HierarchyLevel.L0,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.06,
        description="Metamorphic attention logit scaling and linear homogeneity invariant.",
    ),
    ActionSpec(
        action_id="A03",
        name="ref_op_fp64_linux",
        level=HierarchyLevel.L0,
        target=TargetBackend.LINUX_CPU_FP64,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.10,
        description="Core op high-precision FP64 reference check on Linux x86-64 CPU vs CUDA.",
    ),
    ActionSpec(
        action_id="A04",
        name="ref_op_fp64_mac",
        level=HierarchyLevel.L0,
        target=TargetBackend.MAC_CPU_FP64,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.12,
        description="Cross-ISA ARM64 FP64 reference check on MacBook CPU vs CUDA.",
    ),
    ActionSpec(
        action_id="A05",
        name="diff_op_mps_vs_cuda",
        level=HierarchyLevel.L0,
        target=TargetBackend.CROSS_BACKEND,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.15,
        description="Cross-vendor GPU differential check (Apple Metal 4 MPS vs NVIDIA CUDA).",
    ),
    # L1: Custom kernel forward / backward
    ActionSpec(
        action_id="A06",
        name="kernel_fwd_aligned",
        level=HierarchyLevel.L1,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.12,
        description="Custom Triton kernel forward vs reference on power-of-2 aligned shape (seq=128).",
    ),
    ActionSpec(
        action_id="A07",
        name="kernel_fwd_unaligned",
        level=HierarchyLevel.L1,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.14,
        description="Custom Triton kernel forward vs reference on non-aligned shape (seq=131).",
    ),
    ActionSpec(
        action_id="A08",
        name="kernel_bwd_gradcheck",
        level=HierarchyLevel.L1,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.22,
        description="Finite-difference / FP64 autograd gradient verification on kernel backward.",
    ),
    ActionSpec(
        action_id="A09",
        name="kernel_repeat_determinism",
        level=HierarchyLevel.L1,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.REPEATABLE,
        max_repeats=4,
        nominal_cost=0.20,
        description="5x back-to-back identical kernel replays detecting non-deterministic stream races.",
    ),
    # L2: Single transformer block
    ActionSpec(
        action_id="A10",
        name="block_fwd_fp64_diff",
        level=HierarchyLevel.L2,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.35,
        description="Transformer block forward comparison against FP64 CPU reference.",
    ),
    ActionSpec(
        action_id="A11",
        name="block_bwd_grad_cosine",
        level=HierarchyLevel.L2,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.45,
        description="Transformer block backward gradient cosine similarity and sparse-outlier audit.",
    ),
    ActionSpec(
        action_id="A12",
        name="block_unaligned_bwd",
        level=HierarchyLevel.L2,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.50,
        description="Transformer block forward + backward on unaligned sequence length (seq=131).",
    ),
    ActionSpec(
        action_id="A13",
        name="block_eager_vs_inductor",
        level=HierarchyLevel.L2,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.70,
        description="Differential check between eager and torch.compile Inductor on identical block inputs.",
    ),
    ActionSpec(
        action_id="A14",
        name="block_high_cond_stress",
        level=HierarchyLevel.L2,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=0.40,
        description="High-condition-number / wide-dynamic-range stress test exposing FP16 accumulation defects.",
    ),
    # L3: Full single-GPU training step / optimizer / checkpoint / telemetry
    ActionSpec(
        action_id="A15",
        name="step_single_grad_audit",
        level=HierarchyLevel.L3,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=1.00,
        description="Full single training step inspecting gradient norm distribution and outlier kurtosis.",
    ),
    ActionSpec(
        action_id="A16",
        name="step_multi_opt_drift",
        level=HierarchyLevel.L3,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=1.60,
        description="10-step AdamW trajectory comparing parameter and moment-buffer drift vs FP64.",
    ),
    ActionSpec(
        action_id="A17",
        name="step_checkpoint_resume",
        level=HierarchyLevel.L3,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=1.40,
        description="5-step + save/reload + 5-step trajectory vs uninterrupted 10-step reference.",
    ),
    ActionSpec(
        action_id="A18",
        name="step_compile_telemetry",
        level=HierarchyLevel.L3,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=1.20,
        description="torch._dynamo recompilation counter and graph-break telemetry over 8 steps.",
    ),
    ActionSpec(
        action_id="A19",
        name="step_memory_profile",
        level=HierarchyLevel.L3,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.ONCE,
        nominal_cost=1.10,
        description="Post-step allocated VRAM slope and GC stall profile across 10 steps.",
    ),
    ActionSpec(
        action_id="A20",
        name="step_repeat_race_probe",
        level=HierarchyLevel.L3,
        target=TargetBackend.CUDA_GPU0,
        repeatability=Repeatability.REPEATABLE,
        max_repeats=4,
        nominal_cost=1.50,
        description="Repeated randomized-timing step replay checking output determinism.",
    ),
    # L4: 2-GPU distributed training segment
    ActionSpec(
        action_id="A21",
        name="ddp_grad_rank_parity",
        level=HierarchyLevel.L4,
        target=TargetBackend.CUDA_DDP2,
        repeatability=Repeatability.ONCE,
        nominal_cost=3.50,
        description="2-GPU DDP post-AllReduce rank-0 vs rank-1 and single-GPU equivalent batch parity.",
    ),
    ActionSpec(
        action_id="A22",
        name="ddp_per_rank_timing",
        level=HierarchyLevel.L4,
        target=TargetBackend.CUDA_DDP2,
        repeatability=Repeatability.REPEATABLE,
        max_repeats=3,
        nominal_cost=4.00,
        description="Per-rank compute vs NCCL barrier wait breakdown over 10 distributed steps.",
    ),
    ActionSpec(
        action_id="A23",
        name="ddp_segment_convergence",
        level=HierarchyLevel.L4,
        target=TargetBackend.CUDA_DDP2,
        repeatability=Repeatability.REPEATABLE,
        max_repeats=2,
        nominal_cost=6.00,
        description="25-step 2-GPU distributed training segment checking loss trajectory, throughput, and VRAM.",
    ),
)


def build_default_loss_matrix(
    states: tuple[FaultStateSpec, ...] = BENCHMARK_STATES,
    *,
    l_fn_crit: float = 100.0,
    l_fn_perf: float = 50.0,
    l_fp: float = 15.0,
    l_mis_near_crit: float = 20.0,
    l_mis_far_crit: float = 40.0,
    l_mis_near_perf: float = 15.0,
    l_mis_far_perf: float = 30.0,
    l_esc_healthy: float = 8.0,
    l_esc_fault: float = 10.0,
) -> LossMatrix:
    """Construct the asymmetric terminal loss matrix L(d, f) specified in MATH_SPEC.md Section 3."""
    state_ids = [s.state_id for s in states]
    fault_states = [s for s in states if not s.is_healthy]
    decision_ids = ["ACCEPT"] + [f"DIAGNOSE:{s.state_id}" for s in fault_states] + ["ESCALATE"]

    rows: list[list[float]] = []

    # Row 0: ACCEPT
    accept_row: list[float] = []
    for s in states:
        if s.is_healthy:
            accept_row.append(0.0)
        elif s.severity == FaultSeverity.CRITICAL_CORRECTNESS:
            accept_row.append(l_fn_crit)
        else:
            accept_row.append(l_fn_perf)
    rows.append(accept_row)

    # Rows 1..|F_fault|: DIAGNOSE:<fault_id>
    for d_state in fault_states:
        row: list[float] = []
        for s in states:
            if s.is_healthy:
                row.append(l_fp)
            elif s.state_id == d_state.state_id:
                row.append(0.0)
            else:
                same_cluster = s.cluster == d_state.cluster
                if s.severity == FaultSeverity.CRITICAL_CORRECTNESS:
                    row.append(l_mis_near_crit if same_cluster else l_mis_far_crit)
                else:
                    row.append(l_mis_near_perf if same_cluster else l_mis_far_perf)
        rows.append(row)

    # Final row: ESCALATE
    escalate_row = [l_esc_healthy if s.is_healthy else l_esc_fault for s in states]
    rows.append(escalate_row)

    return LossMatrix(decision_ids=decision_ids, state_ids=state_ids, matrix=rows)
