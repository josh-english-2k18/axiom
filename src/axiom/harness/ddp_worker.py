"""2-GPU DDP + NCCL worker for L4 distributed diagnostic actions (A21, A22, A23).

Invoked via `python -m torch.distributed.run --standalone --nproc_per_node=2 ddp_worker.py ...`
on lambda-vector-ai (2x RTX 4090).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from axiom.core.models import OutcomeSymbol
from axiom.faults.injector import (
    apply_optimizer_state_corruption,
    apply_silent_grad_corruption,
    get_fault_config,
)
from axiom.harness.workload import MICRO_CONFIG, AxiomGPT, make_synthetic_batch
from axiom.oracles.verifiers import (
    DEFAULT_MIXED_PRECISION_ENVELOPE,
    compute_tensor_metrics,
    grade_numerical,
    grade_scalar_threshold,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", required=True, choices=["A21", "A22", "A23"])
    parser.add_argument("--state", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl")
    fault = get_fault_config(args.state)

    try:
        torch.manual_seed(args.seed)
        base_model = AxiomGPT(MICRO_CONFIG).to(device)
        ddp_model = DDP(base_model, device_ids=[local_rank])
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

        if args.action == "A21":  # ddp_grad_rank_parity
            # Full batch of 4 split across 2 ranks (2 samples per rank)
            x_full, y_full = make_synthetic_batch(
                seed=args.seed + 500, batch_size=4, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size
            )
            x_local = x_full[rank * 2 : (rank + 1) * 2].to(device)
            y_local = y_full[rank * 2 : (rank + 1) * 2].to(device)

            opt.zero_grad()
            logits = ddp_model(x_local, hooks=fault)
            loss = F.cross_entropy(logits.reshape(-1, MICRO_CONFIG.vocab_size), y_local.reshape(-1))
            loss.backward()
            apply_silent_grad_corruption(base_model, rate=fault.silent_grad_corrupt_rate, seed=args.seed)

            if fault.ddp_allreduce_defect and rank == 1:
                # Simulate corrupted/scaled collective contribution on rank 1 after sync (F14)
                with torch.no_grad():
                    for p in base_model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(0.5)

            # Gather lm_head gradient from both ranks to rank 0 and compare against single-GPU equivalent batch
            g_local = base_model.lm_head.weight.grad.detach().clone()
            gathered = [torch.empty_like(g_local) for _ in range(world_size)]
            dist.all_gather(gathered, g_local)

            if rank == 0:
                rank_metrics = compute_tensor_metrics(gathered[0], gathered[1])
                # Also check against clean single-GPU equivalent full batch
                torch.manual_seed(args.seed)
                ref_model = AxiomGPT(MICRO_CONFIG).to(device)
                ref_logits = ref_model(x_full.to(device), hooks=fault)
                F.cross_entropy(
                    ref_logits.reshape(-1, MICRO_CONFIG.vocab_size), y_full.to(device).reshape(-1)
                ).backward()
                equiv_metrics = compute_tensor_metrics(gathered[0], ref_model.lm_head.weight.grad)
                combined = {
                    "rank_rel_l2": rank_metrics["rel_l2"],
                    "equiv_rel_l2": equiv_metrics["rel_l2"],
                    "rel_l2": max(rank_metrics["rel_l2"], equiv_metrics["rel_l2"]),
                    "max_abs": max(rank_metrics["max_abs"], equiv_metrics["max_abs"]),
                    "cosine_sim": min(rank_metrics["cosine_sim"], equiv_metrics["cosine_sim"]),
                }
                symbol = grade_numerical(combined, DEFAULT_MIXED_PRECISION_ENVELOPE)
                Path(args.out).write_text(
                    json.dumps({"symbol": symbol.value, "metrics": combined}), encoding="utf-8"
                )

        elif args.action == "A22":  # ddp_per_rank_timing (pre-AllReduce local compute vs barrier)
            fwd_times: list[float] = []
            for s in range(8):
                x, y = make_synthetic_batch(
                    seed=args.seed + 600 + s, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size, device=device
                )
                dist.barrier()
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                if fault.straggler_and_mem_leak and rank == 1:
                    time.sleep(0.035)  # Persistent rank-1 data/compute straggler pre-AllReduce (F15)
                elif fault.benign_perf_jitter and s == 0 and rank == 0:
                    time.sleep(0.020)  # Transient step-0 warmup jitter only (F02)
                opt.zero_grad()
                logits = ddp_model(x, hooks=fault)
                loss = F.cross_entropy(logits.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1))
                torch.cuda.synchronize(device)
                fwd_times.append(time.perf_counter() - t0)
                loss.backward()
                opt.step()

            # Compare steady-state median pre-AllReduce local compute time across ranks (steps 2..7)
            steady_local = torch.tensor([sorted(fwd_times[2:])[len(fwd_times[2:]) // 2]], device=device)
            all_steady = [torch.empty_like(steady_local) for _ in range(world_size)]
            dist.all_gather(all_steady, steady_local)

            if rank == 0:
                t_r0 = float(all_steady[0].item())
                t_r1 = float(all_steady[1].item())
                skew_ratio = max(t_r0, t_r1) / max(min(t_r0, t_r1), 1e-6)
                metrics = {
                    "rank0_pre_sync_sec": t_r0,
                    "rank1_pre_sync_sec": t_r1,
                    "rank_skew_ratio": skew_ratio,
                }
                symbol = grade_scalar_threshold(skew_ratio, pass_max=1.35, fail_min=1.80)
                Path(args.out).write_text(
                    json.dumps({"symbol": symbol.value, "metrics": metrics}), encoding="utf-8"
                )

        elif args.action == "A23":  # ddp_segment_convergence (15 distributed steps)
            losses: list[float] = []
            leaked: list[torch.Tensor] = []
            t_seg = time.perf_counter()
            for s in range(15):
                x, y = make_synthetic_batch(
                    seed=args.seed + 700 + s + rank * 1000,
                    batch_size=2,
                    seq_len=64,
                    vocab_size=MICRO_CONFIG.vocab_size,
                    device=device,
                )
                opt.zero_grad()
                logits = ddp_model(x, hooks=fault)
                loss = F.cross_entropy(logits.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1))
                loss.backward()
                apply_silent_grad_corruption(base_model, rate=fault.silent_grad_corrupt_rate, seed=args.seed + s)
                if fault.ddp_allreduce_defect and rank == 1:
                    with torch.no_grad():
                        for p in base_model.parameters():
                            if p.grad is not None:
                                p.grad.mul_(0.5)
                opt.step()
                if fault.optimizer_state_corrupt and s == 2:
                    apply_optimizer_state_corruption(opt)
                if fault.straggler_and_mem_leak:
                    leaked.append(logits)
                    if rank == 1:
                        time.sleep(0.02)
                losses.append(float(loss.item()))
            torch.cuda.synchronize(device)
            seg_sec = time.perf_counter() - t_seg

            # Check parameter parity between ranks at end of segment
            w_local = base_model.lm_head.weight.detach().clone()
            gathered_w = [torch.empty_like(w_local) for _ in range(world_size)]
            dist.all_gather(gathered_w, w_local)

            if rank == 0:
                parity = compute_tensor_metrics(gathered_w[0], gathered_w[1])
                loss_drop = losses[0] - losses[-1]
                metrics = {
                    "loss_start": losses[0],
                    "loss_end": losses[-1],
                    "loss_drop": loss_drop,
                    "rank_param_rel_l2": parity["rel_l2"],
                    "segment_sec": seg_sec,
                }
                if parity["rel_l2"] > 1e-3 or not torch.isfinite(torch.tensor(losses[-1])).item():
                    symbol = OutcomeSymbol.FAIL
                elif loss_drop < 0.05:
                    symbol = OutcomeSymbol.BORDERLINE
                else:
                    symbol = OutcomeSymbol.PASS
                Path(args.out).write_text(
                    json.dumps({"symbol": symbol.value, "metrics": metrics}), encoding="utf-8"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
