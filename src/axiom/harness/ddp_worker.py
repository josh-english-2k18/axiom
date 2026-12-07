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


def _run_ddp_action_once(
    *,
    action: str,
    state_id: str,
    seed: int,
    rank: int,
    local_rank: int,
    world_size: int,
    device: torch.device,
) -> dict[str, object] | None:
    """Execute one L4 DDP action inside an already-initialized NCCL process group.

    Returns payload dict on rank 0, None on rank 1.
    """
    fault = get_fault_config(state_id)
    dist.barrier()
    torch.cuda.synchronize(device)
    t_action = time.perf_counter()

    torch.manual_seed(seed)
    base_model = AxiomGPT(MICRO_CONFIG).to(device)
    ddp_model = DDP(base_model, device_ids=[local_rank])
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

    if action == "A21":  # ddp_grad_rank_parity
        x_full, y_full = make_synthetic_batch(
            seed=seed + 500, batch_size=4, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size
        )
        x_local = x_full[rank * 2 : (rank + 1) * 2].to(device)
        y_local = y_full[rank * 2 : (rank + 1) * 2].to(device)

        opt.zero_grad()
        logits = ddp_model(x_local, hooks=fault)
        loss = F.cross_entropy(logits.reshape(-1, MICRO_CONFIG.vocab_size), y_local.reshape(-1))
        loss.backward()
        apply_silent_grad_corruption(base_model, rate=fault.silent_grad_corrupt_rate, seed=seed)

        if fault.ddp_allreduce_defect and rank == 1:
            with torch.no_grad():
                for p in base_model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(0.5)

        g_local = base_model.lm_head.weight.grad.detach().clone()
        gathered = [torch.empty_like(g_local) for _ in range(world_size)]
        dist.all_gather(gathered, g_local)
        torch.cuda.synchronize(device)
        wall = time.perf_counter() - t_action

        if rank == 0:
            rank_metrics = compute_tensor_metrics(gathered[0], gathered[1])
            torch.manual_seed(seed)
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
            return {"symbol": symbol.value, "metrics": combined, "wall_seconds": wall}
        return None

    if action == "A22":  # ddp_per_rank_timing
        fwd_times: list[float] = []
        for s in range(8):
            x, y = make_synthetic_batch(
                seed=seed + 600 + s, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size, device=device
            )
            dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if fault.straggler_and_mem_leak and rank == 1:
                time.sleep(0.035)
            elif fault.benign_perf_jitter and s == 0 and rank == 0:
                time.sleep(0.020)
            opt.zero_grad()
            logits = ddp_model(x, hooks=fault)
            loss = F.cross_entropy(logits.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1))
            torch.cuda.synchronize(device)
            fwd_times.append(time.perf_counter() - t0)
            loss.backward()
            opt.step()

        steady_local = torch.tensor([sorted(fwd_times[2:])[len(fwd_times[2:]) // 2]], device=device)
        all_steady = [torch.empty_like(steady_local) for _ in range(world_size)]
        dist.all_gather(all_steady, steady_local)
        torch.cuda.synchronize(device)
        wall = time.perf_counter() - t_action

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
            return {"symbol": symbol.value, "metrics": metrics, "wall_seconds": wall}
        return None

    # A23: ddp_segment_convergence (15 distributed steps)
    losses: list[float] = []
    leaked: list[torch.Tensor] = []
    t_seg = time.perf_counter()
    for s in range(15):
        x, y = make_synthetic_batch(
            seed=seed + 700 + s + rank * 1000,
            batch_size=2,
            seq_len=64,
            vocab_size=MICRO_CONFIG.vocab_size,
            device=device,
            structured=True,
        )
        opt.zero_grad()
        logits = ddp_model(x, hooks=fault)
        loss = F.cross_entropy(logits.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1))
        loss.backward()
        apply_silent_grad_corruption(base_model, rate=fault.silent_grad_corrupt_rate, seed=seed + s)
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

    w_local = base_model.lm_head.weight.detach().clone()
    gathered_w = [torch.empty_like(w_local) for _ in range(world_size)]
    dist.all_gather(gathered_w, w_local)
    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t_action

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
        return {"symbol": symbol.value, "metrics": metrics, "wall_seconds": wall}
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", default="A21", choices=["A21", "A22", "A23"])
    parser.add_argument("--state", default="F00")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-spec", default=None, help="JSON file of batch jobs [{action, state, seed}]")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl")
    try:
        if args.batch_spec:
            jobs = json.loads(Path(args.batch_spec).read_text(encoding="utf-8"))
            results = []
            for job in jobs:
                res = _run_ddp_action_once(
                    action=job["action"],
                    state_id=job["state"],
                    seed=int(job["seed"]),
                    rank=rank,
                    local_rank=local_rank,
                    world_size=world_size,
                    device=device,
                )
                if rank == 0 and res is not None:
                    results.append({**job, **res})
            if rank == 0:
                Path(args.out).write_text(json.dumps(results), encoding="utf-8")
        else:
            res = _run_ddp_action_once(
                action=args.action,
                state_id=args.state,
                seed=args.seed,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                device=device,
            )
            if rank == 0 and res is not None:
                Path(args.out).write_text(json.dumps(res), encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
