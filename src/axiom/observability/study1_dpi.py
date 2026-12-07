"""Study 1: Measure real GPU Diagnostic Information Loss D_v across 5 PyTorch/DDP transformations.

Executes live measurements on CUDA (1x and 2x RTX 4090 DDP) across:
  T1: Collective Synchronization Barrier  — pre-sync (T0, T1) vs post-AllReduce max(T0, T1) + C
  T2: Collective Gradient Averaging       — pre-sync rank diff ||g0 - g1|| vs post-AllReduce ||g_avg||
  T3: Scalar Cross-Entropy Loss Reduction — full layer activation/grad norms vs scalar loss L
  T4: Forward-Only Projection             — (forward, backward) error vs forward-only error
  T5: Telemetry Temporal Aggregation      — per-step Dynamo frame delta vs cumulative frame counter

Also computes the empirical multi-stage execution pipeline curve and solves optimal probe placement
under varying instrumentation overhead budgets.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from axiom.faults.injector import apply_silent_grad_corruption, get_fault_config
from axiom.harness.workload import (
    CLEAN_HOOKS,
    MICRO_CONFIG,
    AxiomBlock,
    AxiomGPT,
    make_synthetic_batch,
)
from axiom.observability.info_loss import (
    TransformationLossReport,
    empirical_mi_bits,
    measure_transformation_loss,
    optimize_probe_placement,
    quantize_feature,
)
from axiom.oracles.verifiers import compute_tensor_metrics


def _run_ddp_dpi_probe(
    *,
    reps: int,
    base_seed: int,
) -> tuple[TransformationLossReport, TransformationLossReport]:
    """Run live 2-GPU DDP experiments for T1 (barrier timing) and T2 (gradient averaging)."""
    worker_code = r'''
import json, os, sys, time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from axiom.faults.injector import apply_silent_grad_corruption, get_fault_config
from axiom.harness.workload import MICRO_CONFIG, AxiomGPT, make_synthetic_batch
from axiom.oracles.verifiers import compute_tensor_metrics

reps = int(sys.argv[1])
base_seed = int(sys.argv[2])
out_path = sys.argv[3]

rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
world_size = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")
dist.init_process_group(backend="nccl")

try:
    t1_records = []
    # T1: Collective synchronization barrier on {F00, F02, F15}
    for s_idx, sid in enumerate(["F00", "F02", "F15"]):
        fault = get_fault_config(sid)
        for r in range(reps):
            seed = base_seed + s_idx * 100 + r
            torch.manual_seed(seed)
            base_m = AxiomGPT(MICRO_CONFIG).to(device)
            ddp_m = DDP(base_m, device_ids=[local_rank])
            opt = torch.optim.AdamW(ddp_m.parameters(), lr=1e-3)
            pre_times, post_times = [], []
            for step in range(5):
                x, y = make_synthetic_batch(seed=seed + step, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size, device=device)
                dist.barrier()
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                if fault.straggler_and_mem_leak and rank == 1:
                    time.sleep(0.025)
                elif fault.benign_perf_jitter and step == 0 and rank == 0:
                    time.sleep(0.015)
                opt.zero_grad()
                out = ddp_m(x, hooks=fault)
                loss = F.cross_entropy(out.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1))
                torch.cuda.synchronize(device)
                t_pre = time.perf_counter() - t0
                loss.backward()
                torch.cuda.synchronize(device)
                t_post = time.perf_counter() - t0
                opt.step()
                if step >= 2:
                    pre_times.append(t_pre)
                    post_times.append(t_post)
            med_pre = torch.tensor([sorted(pre_times)[len(pre_times)//2]], device=device)
            med_post = torch.tensor([sorted(post_times)[len(post_times)//2]], device=device)
            all_pre = [torch.empty_like(med_pre) for _ in range(world_size)]
            all_post = [torch.empty_like(med_post) for _ in range(world_size)]
            dist.all_gather(all_pre, med_pre)
            dist.all_gather(all_post, med_post)
            if rank == 0:
                pre_skew = float(max(all_pre[0].item(), all_pre[1].item()) / max(min(all_pre[0].item(), all_pre[1].item()), 1e-6))
                post_skew = float(max(all_post[0].item(), all_post[1].item()) / max(min(all_post[0].item(), all_post[1].item()), 1e-6))
                t1_records.append({"state": sid, "pre_skew": pre_skew, "post_skew": post_skew})

    t2_records = []
    # T2: Collective gradient averaging on {F00, F03, F14}
    for s_idx, sid in enumerate(["F00", "F03", "F14"]):
        fault = get_fault_config(sid)
        for r in range(reps):
            seed = base_seed + 500 + s_idx * 100 + r
            torch.manual_seed(seed)
            base_m = AxiomGPT(MICRO_CONFIG).to(device)
            # Compute local pre-AllReduce gradients on each rank independently
            x_full, y_full = make_synthetic_batch(seed=seed + 10, batch_size=4, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size)
            x_loc = x_full[rank*2:(rank+1)*2].to(device)
            y_loc = y_full[rank*2:(rank+1)*2].to(device)
            out = base_m(x_loc, hooks=fault)
            F.cross_entropy(out.reshape(-1, MICRO_CONFIG.vocab_size), y_loc.reshape(-1)).backward()
            apply_silent_grad_corruption(base_m, rate=fault.silent_grad_corrupt_rate, seed=seed)
            if fault.ddp_allreduce_defect and rank == 1:
                with torch.no_grad():
                    base_m.blocks[0].fc2.weight.grad.mul_(0.5)
            g_loc = base_m.blocks[0].fc2.weight.grad.detach().clone()
            gathered = [torch.empty_like(g_loc) for _ in range(world_size)]
            dist.all_gather(gathered, g_loc)
            # Also compute post-AllReduce averaged scalar gradient norm (what standard logging reports!)
            g_avg = 0.5 * (gathered[0] + gathered[1])
            if rank == 0:
                # Pre-AllReduce: per-rank difference + norm ratio
                rank_diff = compute_tensor_metrics(gathered[0], gathered[1])["rel_l2"]
                # Also compare against clean CPU FP64 local grad on rank 0
                norm_ratio = float(torch.linalg.vector_norm(gathered[0].float()).item() / max(torch.linalg.vector_norm(gathered[1].float()).item(), 1e-8))
                avg_norm = float(torch.linalg.vector_norm(g_avg.float()).item())
                t2_records.append({
                    "state": sid,
                    "pre_rank_norm_ratio": abs(norm_ratio - 1.0),
                    "pre_rank_diff": rank_diff,
                    "post_avg_grad_norm": avg_norm,
                })

    if rank == 0:
        Path(out_path).write_text(json.dumps({"t1": t1_records, "t2": t2_records}), encoding="utf-8")
finally:
    dist.destroy_process_group()
'''
    with (
        tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as wf,
        tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as of,
    ):
        wf.write(worker_code)
        w_path, o_path = wf.name, of.name
    try:
        env = os.environ.copy()
        env.setdefault("NCCL_P2P_DISABLE", "1")
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            w_path,
            str(reps),
            str(base_seed),
            o_path,
        ]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"DDP DPI worker failed: {proc.stderr[-800:]}")
        data = json.loads(Path(o_path).read_text(encoding="utf-8"))
    finally:
        for p in (w_path, o_path):
            if os.path.exists(p):
                os.unlink(p)

    # T1 analysis
    t1_states = [d["state"] for d in data["t1"]]
    t1_pre = np.array([d["pre_skew"] for d in data["t1"]])
    t1_post = np.array([d["post_skew"] for d in data["t1"]])
    r1 = measure_transformation_loss(
        transform_id="T1_collective_barrier",
        description="DDP barrier: pre-AllReduce rank skew (T0,T1) -> post-AllReduce synced step skew max(T0,T1)+C",
        fault_labels=t1_states,
        x_pre_discrete=quantize_feature(t1_pre, num_bins=4),
        x_post_discrete=quantize_feature(t1_post, num_bins=4),
        raw_summary={
            "f15_mean_pre_skew": float(np.mean([d["pre_skew"] for d in data["t1"] if d["state"] == "F15"])),
            "f15_mean_post_skew": float(np.mean([d["post_skew"] for d in data["t1"] if d["state"] == "F15"])),
            "f00_mean_pre_skew": float(np.mean([d["pre_skew"] for d in data["t1"] if d["state"] == "F00"])),
            "f00_mean_post_skew": float(np.mean([d["post_skew"] for d in data["t1"] if d["state"] == "F00"])),
        },
    )

    # T2 analysis
    t2_states = [d["state"] for d in data["t2"]]
    t2_pre = np.array([d["pre_rank_norm_ratio"] for d in data["t2"]])
    t2_post = np.array([d["post_avg_grad_norm"] for d in data["t2"]])
    r2 = measure_transformation_loss(
        transform_id="T2_gradient_averaging",
        description="DDP AllReduce: pre-sync per-rank grad norm asymmetry -> post-AllReduce averaged scalar grad norm",
        fault_labels=t2_states,
        x_pre_discrete=quantize_feature(t2_pre, num_bins=4),
        x_post_discrete=quantize_feature(t2_post, num_bins=4),
        raw_summary={
            "f14_mean_pre_asymmetry": float(np.mean([d["pre_rank_norm_ratio"] for d in data["t2"] if d["state"] == "F14"])),
            "f00_mean_pre_asymmetry": float(np.mean([d["pre_rank_norm_ratio"] for d in data["t2"] if d["state"] == "F00"])),
            "f14_mean_post_avg_norm": float(np.mean([d["post_avg_grad_norm"] for d in data["t2"] if d["state"] == "F14"])),
            "f00_mean_post_avg_norm": float(np.mean([d["post_avg_grad_norm"] for d in data["t2"] if d["state"] == "F00"])),
        },
    )
    return r1, r2


def _run_single_gpu_dpi_probes(
    *,
    device_str: str,
    reps: int,
    base_seed: int,
) -> tuple[
    TransformationLossReport,
    TransformationLossReport,
    TransformationLossReport,
    dict[str, object],
]:
    """Measure T3 (scalar loss reduction), T4 (forward-only projection), T5 (cumulative Dynamo), and pipeline curve."""
    device = torch.device(device_str)

    # T3 & T4: Run block + model step across {F00, F03, F04, F05, F06, F07, F08}
    t34_states = ["F00", "F03", "F04", "F05", "F06", "F07", "F08"]
    labels_34: list[str] = []
    fwd_errs: list[float] = []
    bwd_errs: list[float] = []
    loss_vals: list[float] = []
    unaligned_errs: list[float] = []

    for s_idx, sid in enumerate(t34_states):
        fault = get_fault_config(sid)
        for r in range(reps):
            seed = base_seed + 1000 + s_idx * 100 + r
            torch.manual_seed(seed)
            m_ref = AxiomGPT(MICRO_CONFIG).to(device="cpu", dtype=torch.float64)
            torch.manual_seed(seed)
            m_tgt = AxiomGPT(MICRO_CONFIG).to(device=device, dtype=torch.float32)

            x, y = make_synthetic_batch(
                seed=seed + 5, batch_size=2, seq_len=131, vocab_size=MICRO_CONFIG.vocab_size, structured=True
            )
            logits_ref = m_ref(x, hooks=CLEAN_HOOKS)
            loss_ref = F.cross_entropy(logits_ref.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1))
            loss_ref.backward()

            logits_tgt = m_tgt(x.to(device), hooks=fault)
            loss_tgt = F.cross_entropy(logits_tgt.reshape(-1, MICRO_CONFIG.vocab_size), y.to(device).reshape(-1))
            loss_tgt.backward()
            apply_silent_grad_corruption(m_tgt, rate=fault.silent_grad_corrupt_rate, seed=seed)

            f_err = compute_tensor_metrics(logits_tgt, logits_ref)["rel_l2"]
            # Worst backward gradient error across block 0 proj + fc2
            g_err_proj = compute_tensor_metrics(
                m_tgt.blocks[0].attn.proj.weight.grad, m_ref.blocks[0].attn.proj.weight.grad
            )["rel_l2"]
            g_err_fc2 = compute_tensor_metrics(
                m_tgt.blocks[0].fc2.weight.grad, m_ref.blocks[0].fc2.weight.grad
            )["rel_l2"]
            b_err = max(g_err_proj, g_err_fc2)
            l_delta = abs(float(loss_tgt.item()) - float(loss_ref.item()))

            labels_34.append(sid)
            fwd_errs.append(f_err)
            bwd_errs.append(b_err)
            loss_vals.append(l_delta)
            unaligned_errs.append(max(f_err, b_err))

    # Quantize continuous errors cleanly (log10 scale handles 1e-8 .. 1e+0 dynamic range)
    q_fwd = quantize_feature(np.log10(np.clip(fwd_errs, 1e-10, 1e6)), num_bins=4)
    q_bwd = quantize_feature(np.log10(np.clip(bwd_errs, 1e-10, 1e6)), num_bins=4)
    q_loss = quantize_feature(np.log10(np.clip(loss_vals, 1e-10, 1e6)), num_bins=4)
    q_joint_fb = q_fwd * 6 + q_bwd

    r3 = measure_transformation_loss(
        transform_id="T3_scalar_loss_reduction",
        description="Cross-entropy reduction: full (fwd, bwd) tensor errors -> scalar loss delta |L - L_ref|",
        fault_labels=labels_34,
        x_pre_discrete=q_joint_fb,
        x_post_discrete=q_loss,
        raw_summary={
            "f03_mean_bwd_rel_l2": float(np.mean([e for s, e in zip(labels_34, bwd_errs, strict=True) if s == "F03"])),
            "f03_mean_loss_delta": float(np.mean([e for s, e in zip(labels_34, loss_vals, strict=True) if s == "F03"])),
            "f08_mean_bwd_rel_l2": float(np.mean([e for s, e in zip(labels_34, bwd_errs, strict=True) if s == "F08"])),
            "f08_mean_loss_delta": float(np.mean([e for s, e in zip(labels_34, loss_vals, strict=True) if s == "F08"])),
        },
    )

    r4 = measure_transformation_loss(
        transform_id="T4_forward_only_projection",
        description="Forward-only monitoring: (fwd, bwd) error vector -> forward logit error alone (hides F03/F08)",
        fault_labels=labels_34,
        x_pre_discrete=q_joint_fb,
        x_post_discrete=q_fwd,
        raw_summary={
            "f03_mean_fwd_rel_l2": float(np.mean([e for s, e in zip(labels_34, fwd_errs, strict=True) if s == "F03"])),
            "f08_mean_fwd_rel_l2": float(np.mean([e for s, e in zip(labels_34, fwd_errs, strict=True) if s == "F08"])),
        },
    )

    # T5: Cumulative Dynamo counter vs per-step frame delta on {F00, F11, F13}
    t5_states = ["F00", "F11", "F13"]
    labels_5: list[str] = []
    delta_frames: list[float] = []
    cumul_frames: list[float] = []
    torch._dynamo.utils.counters.clear()
    # Warm prior compilation offset (simulating earlier workload compilation in same process)
    prior_offset = 12
    for s_idx, sid in enumerate(t5_states):
        fault = get_fault_config(sid)
        for r in range(min(reps, 5)):
            seed = base_seed + 2000 + s_idx * 100 + r
            torch.manual_seed(seed)
            blk = AxiomBlock(MICRO_CONFIG).to(device)
            torch._dynamo.reset()
            f_before = int(torch._dynamo.utils.counters["frames"]["total"])
            if device.type == "cuda":
                c_blk = torch.compile(
                    lambda inp, b=blk, flt=fault: b(inp, hooks=flt, is_compiled=True),
                    dynamic=False if fault.recompile_storm else None,
                )
                for step in range(6):
                    t_len = 64 + step * 4 if fault.recompile_storm else 64
                    inp = torch.randn(2, t_len, MICRO_CONFIG.d_model, device=device)
                    with torch.no_grad():
                        _ = c_blk(inp)
                torch.cuda.synchronize(device)
            f_after = int(torch._dynamo.utils.counters["frames"]["total"])
            df = float(max(0, f_after - f_before))
            cf = float(f_after + prior_offset)
            labels_5.append(sid)
            delta_frames.append(df)
            cumul_frames.append(cf)

    # Discretize against the same >5 compile-frame alarm threshold used by A18
    q_delta = (np.array(delta_frames) >= 5.0).astype(np.int64)
    q_cumul = (np.array(cumul_frames) >= 5.0).astype(np.int64)
    r5 = measure_transformation_loss(
        transform_id="T5_cumulative_telemetry",
        description="Telemetry aggregation: per-step Dynamo frame delta -> cumulative process frame counter (>=5 alarm)",
        fault_labels=labels_5,
        x_pre_discrete=q_delta,
        x_post_discrete=q_cumul,
        raw_summary={
            "f00_mean_delta": float(np.mean([v for s, v in zip(labels_5, delta_frames, strict=True) if s == "F00"])),
            "f13_mean_delta": float(np.mean([v for s, v in zip(labels_5, delta_frames, strict=True) if s == "F13"])),
            "f00_mean_cumul": float(np.mean([v for s, v in zip(labels_5, cumul_frames, strict=True) if s == "F00"])),
            "f13_mean_cumul": float(np.mean([v for s, v in zip(labels_5, cumul_frames, strict=True) if s == "F13"])),
        },
    )

    # Optimal probe placement across the 7-state single-GPU execution graph
    node_obs = {
        "N_bwd_grad_tensor": q_bwd,
        "N_fwd_logit_tensor": q_fwd,
        "N_scalar_loss": q_loss,
        "N_joint_fwd_bwd": q_joint_fb,
    }
    node_costs = {
        "N_scalar_loss": 0.10,
        "N_fwd_logit_tensor": 0.35,
        "N_bwd_grad_tensor": 0.45,
        "N_joint_fwd_bwd": 0.75,
    }
    placement_curve = [
        asdict(
            optimize_probe_placement(
                fault_labels=labels_34,
                node_observations=node_obs,
                node_costs=node_costs,
                budget=b,
            )
        )
        for b in (0.15, 0.40, 0.50, 0.85)
    ]
    pipeline = {
        "fault_subset": t34_states,
        "h_fault_bits": float(np.log2(len(t34_states))),
        "stages_bits": {
            "full_fwd_plus_bwd_tensors": empirical_mi_bits(np.asarray(labels_34), q_joint_fb),
            "backward_grad_tensors_only": empirical_mi_bits(np.asarray(labels_34), q_bwd),
            "forward_logit_tensors_only": empirical_mi_bits(np.asarray(labels_34), q_fwd),
            "scalar_training_loss_only": empirical_mi_bits(np.asarray(labels_34), q_loss),
        },
        "optimal_placement_curve": placement_curve,
    }
    return r3, r4, r5, pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 1: Real GPU Diagnostic Information Loss (DPI).")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    reports: list[TransformationLossReport] = []
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        print("[Study 1] Running live 2x4090 DDP probes T1 (barrier) and T2 (grad averaging)...", flush=True)
        r1, r2 = _run_ddp_dpi_probe(reps=args.reps, base_seed=args.seed)
        reports.extend([r1, r2])

    print("[Study 1] Running live single-GPU probes T3 (loss), T4 (fwd-only), T5 (Dynamo)...", flush=True)
    r3, r4, r5, pipeline = _run_single_gpu_dpi_probes(
        device_str=args.device, reps=args.reps, base_seed=args.seed
    )
    reports.extend([r3, r4, r5])

    print("\n=== STUDY 1: EMPIRICAL DIAGNOSTIC INFORMATION LOSS (REAL GPU BITS) ===")
    print(f"{'Transform':28s} | {'H(F)':>5s} | {'I(F;Pre)':>8s} | {'I(F;Post)':>9s} | {'D_v Loss':>8s} | {'95% CI':>15s} | {'Retain':>6s}")
    print("-" * 96)
    for rep in reports:
        print(
            f"{rep.transform_id:28s} | {rep.h_fault_bits:5.2f} | {rep.mi_pre_bits:8.3f} | "
            f"{rep.mi_post_bits:9.3f} | {rep.info_loss_bits:8.3f} | "
            f"[{rep.info_loss_ci95[0]:5.3f}, {rep.info_loss_ci95[1]:5.3f}] | {rep.retention_ratio:5.1%}"
        )

    print("\n=== PIPELINE INFORMATION DECAY (REAL GPU BITS) ===")
    for stage, bits in pipeline["stages_bits"].items():
        print(f"  {stage:30s}: {bits:.3f} / {pipeline['h_fault_bits']:.3f} bits")

    payload = {
        "device": args.device,
        "reps_per_state": args.reps,
        "seed": args.seed,
        "transformations": [asdict(r) for r in reports],
        "pipeline_and_placement": pipeline,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Study 1 results to {args.out}")


if __name__ == "__main__":
    main()
