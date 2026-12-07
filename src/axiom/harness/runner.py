"""Executable action harness for L0-L4 validation probes (A00-A23).

Runs locally on MacBook (mac_cpu_fp64 / mac_mps) or on lambda-vector-ai
(linux_cpu_fp64 / cuda_gpu0 / cuda_ddp2). Emits sanitized Observation objects
with measured physical ExecutionCost and zero ground-truth leakage.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from axiom.core.models import ExecutionCost, Observation, OutcomeSymbol
from axiom.faults.injector import (
    InjectedFaultConfig,
    apply_optimizer_state_corruption,
    apply_silent_grad_corruption,
    get_fault_config,
)
from axiom.harness.workload import (
    CLEAN_HOOKS,
    MICRO_CONFIG,
    AxiomBlock,
    AxiomGPT,
    custom_rmsnorm,
    make_synthetic_batch,
    rmsnorm_reference,
)
from axiom.oracles.verifiers import (
    DEFAULT_FP32_ENVELOPE,
    DEFAULT_MIXED_PRECISION_ENVELOPE,
    compute_tensor_metrics,
    grade_causal_leakage,
    grade_numerical,
    grade_scalar_threshold,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _make_cost(
    *,
    device: torch.device,
    wall_seconds: float,
    gpu_count: int = 0,
    compile_seconds: float = 0.0,
    transfer_seconds: float = 0.0,
) -> ExecutionCost:
    if device.type == "cuda":
        g_cnt = max(1, gpu_count)
        return ExecutionCost.from_measurements(
            wall_seconds=wall_seconds,
            gpu_seconds=wall_seconds * g_cnt,
            gpu_count=g_cnt,
            compile_seconds=compile_seconds,
            transfer_seconds=transfer_seconds,
        )
    if device.type == "mps":
        return ExecutionCost.from_measurements(
            wall_seconds=wall_seconds,
            mps_seconds=wall_seconds,
            compile_seconds=compile_seconds,
            transfer_seconds=transfer_seconds,
        )
    return ExecutionCost.from_measurements(
        wall_seconds=wall_seconds,
        cpu_seconds=wall_seconds,
        compile_seconds=compile_seconds,
        transfer_seconds=transfer_seconds,
    )


def _seeded_block(seed: int, device: torch.device, dtype: torch.dtype = torch.float32) -> AxiomBlock:
    torch.manual_seed(seed)
    blk = AxiomBlock(MICRO_CONFIG).to(device=device, dtype=dtype)
    return blk


def _seeded_model(seed: int, device: torch.device, dtype: torch.dtype = torch.float32) -> AxiomGPT:
    torch.manual_seed(seed)
    return AxiomGPT(MICRO_CONFIG).to(device=device, dtype=dtype)


def _maybe_async_race_perturb(
    tensor: torch.Tensor, fault: InjectedFaultConfig, seed: int, repeat_index: int
) -> torch.Tensor:
    """Mechanically simulate an intermittent missing CUDA stream sync race (F12)."""
    if fault.async_race_prob <= 0.0:
        return tensor
    # Use genuine non-deterministic run-time RNG combined with repeat_index
    rng = torch.Generator(device="cpu")
    rng.manual_seed((seed * 1315423911 + repeat_index * 2654435761 + time.time_ns()) & 0x7FFFFFFF)
    if float(torch.rand(1, generator=rng).item()) < fault.async_race_prob:
        # Stale/partially overwritten slice from unsynchronized producer stream
        out = tensor.clone()
        out[..., ::7] = out[..., ::7] * 0.4 + 0.12
        return out
    return tensor


def _target_dtype(fault: InjectedFaultConfig, device: torch.device) -> torch.dtype:
    if fault.benign_precision_mode and device.type in ("cuda", "mps"):
        return torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    return torch.float32


def execute_action(
    *,
    action_id: str,
    fault: InjectedFaultConfig,
    seed: int,
    device_str: str = "cpu",
    case_id: str = "case_local",
    repeat_index: int = 0,
) -> Observation:
    """Execute one diagnostic action against the hidden fault config and return a sanitized Observation."""
    device = torch.device(device_str)
    _sync_device(device)
    t0 = time.perf_counter()
    compile_sec = 0.0
    gpu_count = 1 if device.type == "cuda" else 0
    metrics: dict[str, float] = {}
    symbol = OutcomeSymbol.PASS

    try:
        # ---------------- L0: Individual Operations ----------------
        if action_id == "A00":  # inv_softmax_norm
            gen = torch.Generator(device="cpu").manual_seed(seed)
            q = torch.randn(2, 4, 64, 64, generator=gen).to(device)
            k = torch.randn(2, 4, 64, 64, generator=gen).to(device)
            scale = 1.0 / (64 ** fault.softmax_scale_exponent)
            if fault.force_fp16_accum and device.type != "cpu":
                scores = torch.matmul(q.half(), k.transpose(-2, -1).half()) * scale
                probs = F.softmax(scores, dim=-1).float()
            else:
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                probs = F.softmax(scores, dim=-1)
            ref_scores = torch.matmul(q.cpu().double(), k.cpu().double().transpose(-2, -1)) * (64 ** -0.5)
            ref_probs = F.softmax(ref_scores, dim=-1)
            row_err = float((probs.sum(dim=-1) - 1.0).abs().max().item())
            m = compute_tensor_metrics(probs, ref_probs)
            m["row_sum_err"] = row_err
            metrics = m
            symbol = grade_numerical(m, DEFAULT_MIXED_PRECISION_ENVELOPE)

        elif action_id == "A01":  # inv_causal_leakage (metamorphic)
            blk = _seeded_block(seed, device)
            gen = torch.Generator(device="cpu").manual_seed(seed + 1)
            x1 = torch.randn(2, 64, MICRO_CONFIG.d_model, generator=gen).to(device)
            x2 = x1.clone()
            x2[:, 32:, :] += 5.0  # perturb future tokens >= 32
            with torch.no_grad():
                y1 = blk.attn(x1, hooks=fault)
                y2 = blk.attn(x2, hooks=fault)
            max_past_delta = float((y1[:, :32, :] - y2[:, :32, :]).abs().max().item())
            metrics = {"max_past_delta": max_past_delta}
            symbol = grade_causal_leakage(max_past_delta)

        elif action_id == "A02":  # inv_scaling_linearity (metamorphic attention scale check)
            gen = torch.Generator(device="cpu").manual_seed(seed + 2)
            q = torch.randn(2, 4, 32, 64, generator=gen).to(device)
            k = torch.randn(2, 4, 32, 64, generator=gen).to(device)
            v = torch.randn(2, 4, 32, 64, generator=gen).to(device)
            scale_actual = 1.0 / (64 ** fault.softmax_scale_exponent)
            scale_ref = 1.0 / (64 ** 0.5)
            out_actual = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale_actual, dim=-1) @ v
            out_ref = (
                F.softmax(torch.matmul(q.cpu().double(), k.cpu().double().transpose(-2, -1)) * scale_ref, dim=-1)
                @ v.cpu().double()
            )
            metrics = compute_tensor_metrics(out_actual, out_ref)
            symbol = grade_numerical(metrics, DEFAULT_MIXED_PRECISION_ENVELOPE)

        elif action_id in ("A03", "A04", "A05"):  # FP64 CPU reference & cross-backend differential
            dtype = _target_dtype(fault, device)
            blk_ref = _seeded_block(seed, torch.device("cpu"), dtype=torch.float64)
            blk_tgt = _seeded_block(seed, device, dtype=dtype)
            gen = torch.Generator(device="cpu").manual_seed(seed + 3)
            x_cpu = torch.randn(2, 64, MICRO_CONFIG.d_model, generator=gen, dtype=torch.float64)
            with torch.no_grad():
                y_ref = blk_ref.attn(x_cpu, hooks=CLEAN_HOOKS)
                y_tgt = blk_tgt.attn(x_cpu.to(dtype=dtype).to(device=device), hooks=fault)
                y_tgt = _maybe_async_race_perturb(y_tgt, fault, seed, repeat_index)
            metrics = compute_tensor_metrics(y_tgt, y_ref)
            env = DEFAULT_MIXED_PRECISION_ENVELOPE if dtype != torch.float32 else DEFAULT_FP32_ENVELOPE
            symbol = grade_numerical(metrics, env)

        # ---------------- L1: Custom Kernel Forward / Backward ----------------
        elif action_id in ("A06", "A07"):  # kernel_fwd_aligned (128) vs unaligned (131)
            seq_len = 128 if action_id == "A06" else 131
            gen = torch.Generator(device="cpu").manual_seed(seed + 6)
            x = torch.randn(4, seq_len, MICRO_CONFIG.d_model, generator=gen).to(device)
            w = torch.ones(MICRO_CONFIG.d_model, device=device)
            with torch.no_grad():
                y_actual = custom_rmsnorm(x, w, hooks=fault)
                y_actual = _maybe_async_race_perturb(y_actual, fault, seed, repeat_index)
                y_ref = rmsnorm_reference(x.cpu().double(), w.cpu().double())
            metrics = compute_tensor_metrics(y_actual, y_ref)
            symbol = grade_numerical(metrics, DEFAULT_FP32_ENVELOPE)

        elif action_id == "A08":  # kernel_bwd_gradcheck
            blk_ref = _seeded_block(seed, torch.device("cpu"), dtype=torch.float64)
            blk_tgt = _seeded_block(seed, device, dtype=torch.float32)
            gen = torch.Generator(device="cpu").manual_seed(seed + 8)
            x_ref = torch.randn(2, 32, MICRO_CONFIG.d_model, generator=gen, dtype=torch.float64, requires_grad=True)
            x_tgt = x_ref.detach().to(dtype=torch.float32).to(device=device).requires_grad_(True)
            loss_ref = blk_ref.attn(x_ref, hooks=CLEAN_HOOKS).pow(2).mean()
            loss_ref.backward()
            loss_tgt = blk_tgt.attn(x_tgt, hooks=fault).pow(2).mean()
            loss_tgt.backward()
            metrics = compute_tensor_metrics(blk_tgt.attn.proj.weight.grad, blk_ref.attn.proj.weight.grad)
            symbol = grade_numerical(metrics, DEFAULT_FP32_ENVELOPE)

        elif action_id == "A09":  # kernel_repeat_determinism (5x back-to-back)
            gen = torch.Generator(device="cpu").manual_seed(seed + 9)
            x = torch.randn(4, 128, MICRO_CONFIG.d_model, generator=gen).to(device)
            w = torch.ones(MICRO_CONFIG.d_model, device=device)
            with torch.no_grad():
                outputs = [
                    _maybe_async_race_perturb(custom_rmsnorm(x, w, hooks=fault), fault, seed, repeat_index * 10 + r)
                    for r in range(5)
                ]
            max_delta = max(float((o - outputs[0]).abs().max().item()) for o in outputs[1:])
            metrics = {"max_replay_delta": max_delta}
            symbol = grade_scalar_threshold(max_delta, pass_max=1e-6, fail_min=1e-3)

        # ---------------- L2: Single Transformer Block ----------------
        elif action_id in ("A10", "A11", "A12", "A14"):
            seq_len = 131 if action_id == "A12" else 64
            scale_in = 8.0 if action_id == "A14" else 1.0  # high-condition stress for F04
            dtype = _target_dtype(fault, device)
            blk_ref = _seeded_block(seed, torch.device("cpu"), dtype=torch.float64)
            blk_tgt = _seeded_block(seed, device, dtype=dtype)
            gen = torch.Generator(device="cpu").manual_seed(seed + 10)
            x_ref = (torch.randn(2, seq_len, MICRO_CONFIG.d_model, generator=gen, dtype=torch.float64) * scale_in).requires_grad_(True)
            x_tgt = x_ref.detach().to(dtype=dtype).to(device=device).requires_grad_(True)

            y_ref = blk_ref(x_ref, hooks=CLEAN_HOOKS)
            y_tgt = _maybe_async_race_perturb(blk_tgt(x_tgt, hooks=fault), fault, seed, repeat_index)

            if action_id in ("A10", "A14"):
                metrics = compute_tensor_metrics(y_tgt, y_ref)
                env = DEFAULT_MIXED_PRECISION_ENVELOPE if dtype != torch.float32 else DEFAULT_FP32_ENVELOPE
                symbol = grade_numerical(metrics, env)
            else:
                y_ref.pow(2).mean().backward()
                y_tgt.pow(2).mean().backward()
                if fault.silent_grad_corrupt_rate > 0.0:
                    # Apply sparse corruption on fc2.weight.grad in block-level backward check
                    g = blk_tgt.fc2.weight.grad
                    if g is not None:
                        flat = g.reshape(-1)
                        n_c = max(1, int(flat.numel() * fault.silent_grad_corrupt_rate))
                        idx = torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(seed + 777))[:n_c].to(g.device)
                        flat[idx] = -flat[idx] * 8.0 + 0.05
                # Aggregate worst gradient error across key block weights
                worst_m = None
                for name, p_ref in blk_ref.named_parameters():
                    p_tgt = dict(blk_tgt.named_parameters())[name]
                    m = compute_tensor_metrics(p_tgt.grad, p_ref.grad)
                    if worst_m is None or m["rel_l2"] > worst_m["rel_l2"]:
                        worst_m = m
                assert worst_m is not None
                metrics = worst_m
                env = DEFAULT_MIXED_PRECISION_ENVELOPE if dtype != torch.float32 else DEFAULT_FP32_ENVELOPE
                symbol = grade_numerical(metrics, env)

        elif action_id == "A13":  # block_eager_vs_inductor
            blk = _seeded_block(seed, device, dtype=torch.float32)
            gen = torch.Generator(device="cpu").manual_seed(seed + 13)
            x = torch.randn(2, 64, MICRO_CONFIG.d_model, generator=gen).to(device)
            with torch.no_grad():
                y_eager = blk(x, hooks=fault, is_compiled=False)
                tc0 = time.perf_counter()
                if device.type == "cuda":
                    compiled_fn = torch.compile(lambda inp: blk(inp, hooks=fault, is_compiled=True), backend="inductor")
                    y_comp = compiled_fn(x)
                else:
                    y_comp = blk(x, hooks=fault, is_compiled=True)
                _sync_device(device)
                compile_sec = time.perf_counter() - tc0
            metrics = compute_tensor_metrics(y_comp, y_eager)
            symbol = grade_numerical(metrics, DEFAULT_FP32_ENVELOPE)

        # ---------------- L3: Complete Single-GPU Training Step / Telemetry ----------------
        elif action_id == "A15":  # step_single_grad_audit
            m_ref = _seeded_model(seed, torch.device("cpu"), dtype=torch.float64)
            m_tgt = _seeded_model(seed, device, dtype=_target_dtype(fault, device))
            x, y = make_synthetic_batch(seed=seed + 15, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size)
            logits_ref = m_ref(x, hooks=CLEAN_HOOKS)
            F.cross_entropy(logits_ref.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1)).backward()
            logits_tgt = m_tgt(x.to(device), hooks=fault)
            F.cross_entropy(logits_tgt.float().reshape(-1, MICRO_CONFIG.vocab_size), y.to(device).reshape(-1)).backward()
            apply_silent_grad_corruption(m_tgt, rate=fault.silent_grad_corrupt_rate, seed=seed)
            metrics = compute_tensor_metrics(
                m_tgt.blocks[0].fc2.weight.grad, m_ref.blocks[0].fc2.weight.grad
            )
            symbol = grade_numerical(metrics, DEFAULT_MIXED_PRECISION_ENVELOPE)

        elif action_id == "A16":  # step_multi_opt_drift (6 steps AdamW vs FP64)
            m_ref = _seeded_model(seed, torch.device("cpu"), dtype=torch.float64)
            m_tgt = _seeded_model(seed, device, dtype=torch.float32)
            opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
            opt_tgt = torch.optim.AdamW(m_tgt.parameters(), lr=1e-3)
            for s in range(6):
                x, y = make_synthetic_batch(seed=seed + 100 + s, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size)
                opt_ref.zero_grad()
                F.cross_entropy(m_ref(x, hooks=CLEAN_HOOKS).reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1)).backward()
                opt_ref.step()

                opt_tgt.zero_grad()
                F.cross_entropy(m_tgt(x.to(device), hooks=fault).reshape(-1, MICRO_CONFIG.vocab_size), y.to(device).reshape(-1)).backward()
                apply_silent_grad_corruption(m_tgt, rate=fault.silent_grad_corrupt_rate, seed=seed + s)
                opt_tgt.step()
                if fault.optimizer_state_corrupt and s == 1:
                    apply_optimizer_state_corruption(opt_tgt)
            metrics = compute_tensor_metrics(m_tgt.lm_head.weight, m_ref.lm_head.weight)
            symbol = grade_numerical(metrics, DEFAULT_MIXED_PRECISION_ENVELOPE)

        elif action_id == "A17":  # step_checkpoint_resume
            m_unint = _seeded_model(seed, device, dtype=torch.float32)
            m_res = _seeded_model(seed, device, dtype=torch.float32)
            opt_u = torch.optim.AdamW(m_unint.parameters(), lr=1e-3)
            opt_r = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
            for s in range(6):
                x, y = make_synthetic_batch(seed=seed + 200 + s, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size, device=device)
                opt_u.zero_grad()
                F.cross_entropy(m_unint(x, hooks=fault).reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1)).backward()
                opt_u.step()

                opt_r.zero_grad()
                F.cross_entropy(m_res(x, hooks=fault).reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1)).backward()
                opt_r.step()

                if s == 2:
                    ckpt_model = copy.deepcopy(m_res.state_dict())
                    ckpt_opt = copy.deepcopy(opt_r.state_dict())
                    m_res.load_state_dict(ckpt_model)
                    if fault.checkpoint_restore_drift:
                        # Silently drop optimizer state on resume (F10)
                        opt_r = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
                    else:
                        opt_r.load_state_dict(ckpt_opt)
            metrics = compute_tensor_metrics(m_res.lm_head.weight, m_unint.lm_head.weight)
            symbol = grade_numerical(metrics, DEFAULT_FP32_ENVELOPE)

        elif action_id == "A18":  # step_compile_telemetry (recompile storm F13)
            blk = _seeded_block(seed, device, dtype=torch.float32)
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            recompiles = 0
            if device.type == "cuda":
                tc0 = time.perf_counter()
                frames_before = int(torch._dynamo.utils.counters["frames"]["total"])
                compiled_blk = torch.compile(
                    lambda inp: blk(inp, hooks=fault, is_compiled=True),
                    dynamic=False if fault.recompile_storm else None,
                )
                for s in range(8):
                    # F13 forces unique shapes every step triggering guard thrashing
                    t_len = 64 + s * 4 if fault.recompile_storm else 64
                    x = torch.randn(2, t_len, MICRO_CONFIG.d_model, device=device)
                    with torch.no_grad():
                        _ = compiled_blk(x)
                _sync_device(device)
                compile_sec = time.perf_counter() - tc0
                frames_after = int(torch._dynamo.utils.counters["frames"]["total"])
                recompiles = max(0, frames_after - frames_before)
            else:
                recompiles = 8 if fault.recompile_storm else 1
            metrics = {"compile_frames": float(recompiles), "compile_seconds": compile_sec}
            symbol = grade_scalar_threshold(float(recompiles), pass_max=2.0, fail_min=5.0)

        elif action_id == "A19":  # step_memory_profile (retained activation leak F15)
            model = _seeded_model(seed, device, dtype=torch.float32)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            leaked_refs: list[torch.Tensor] = []
            mem_mb: list[float] = []
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for s in range(8):
                x, y = make_synthetic_batch(seed=seed + 300 + s, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size, device=device)
                opt.zero_grad(set_to_none=True)
                out = model(x, hooks=fault)
                loss = F.cross_entropy(out.reshape(-1, MICRO_CONFIG.vocab_size), y.reshape(-1))
                loss.backward()
                opt.step()
                if fault.straggler_and_mem_leak:
                    # Retain graph/activation tensor across steps (F15)
                    leaked_refs.append(out)
                _sync_device(device)
                if device.type == "cuda":
                    mem_mb.append(torch.cuda.memory_allocated(device) / (1024**2))
                elif device.type == "mps":
                    mem_mb.append(torch.mps.current_allocated_memory() / (1024**2))
                else:
                    mem_mb.append(float(len(leaked_refs) * 2.0))
            growth_mb = mem_mb[-1] - mem_mb[1]
            metrics = {"mem_start_mb": mem_mb[1], "mem_end_mb": mem_mb[-1], "mem_growth_mb": growth_mb}
            symbol = grade_scalar_threshold(growth_mb, pass_max=0.25, fail_min=1.0)

        elif action_id == "A20":  # step_repeat_race_probe
            model = _seeded_model(seed, device, dtype=torch.float32)
            x, _ = make_synthetic_batch(seed=seed + 400, batch_size=2, seq_len=64, vocab_size=MICRO_CONFIG.vocab_size, device=device)
            with torch.no_grad():
                outs = [
                    _maybe_async_race_perturb(model(x, hooks=fault), fault, seed, repeat_index * 10 + r)
                    for r in range(4)
                ]
            max_delta = max(float((o - outs[0]).abs().max().item()) for o in outs[1:])
            metrics = {"max_step_replay_delta": max_delta}
            symbol = grade_scalar_threshold(max_delta, pass_max=1e-6, fail_min=1e-3)

        # ---------------- L4: 2-GPU Distributed Training (DDP + NCCL) ----------------
        elif action_id in ("A21", "A22", "A23"):
            if device.type != "cuda" or torch.cuda.device_count() < 2:
                raise RuntimeError(f"Action {action_id} requires >=2 CUDA GPUs (cuda_ddp2)")
            gpu_count = 2
            worker_path = Path(__file__).with_name("ddp_worker.py")
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                result_file = tmp.name
            try:
                env = os.environ.copy()
                # RTX 4090s have no P2P; explicit NCCL_P2P_DISABLE avoids P2P probe overhead
                env.setdefault("NCCL_P2P_DISABLE", "1")
                cmd = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=2",
                    str(worker_path),
                    "--action",
                    action_id,
                    "--state",
                    fault.state_id,
                    "--seed",
                    str(seed),
                    "--repeat",
                    str(repeat_index),
                    "--out",
                    result_file,
                ]
                proc = subprocess.run(
                    cmd, check=False, capture_output=True, text=True, timeout=180, env=env
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"DDP worker failed (rc={proc.returncode}): {proc.stderr[-600:]}")
                ddp_payload = json.loads(Path(result_file).read_text(encoding="utf-8"))
                metrics = {k: float(v) for k, v in ddp_payload["metrics"].items()}
                symbol = OutcomeSymbol(ddp_payload["symbol"])
            finally:
                if os.path.exists(result_file):
                    os.unlink(result_file)

        else:
            raise ValueError(f"Unknown action_id: {action_id}")

    except Exception as exc:  # noqa: BLE001 — capture any runtime/CUDA fault as OutcomeSymbol.ERROR
        symbol = OutcomeSymbol.ERROR
        metrics["error_flag"] = 1.0
        _sync_device(device)
        wall = time.perf_counter() - t0
        return Observation(
            case_id=case_id,
            action_id=action_id,
            repeat_index=repeat_index,
            symbol=symbol.value,
            metrics=metrics,
            execution_cost=_make_cost(device=device, wall_seconds=wall, gpu_count=gpu_count),
            notes=f"{type(exc).__name__}: {str(exc)[:200]}",
        )

    _sync_device(device)
    wall = time.perf_counter() - t0
    return Observation(
        case_id=case_id,
        action_id=action_id,
        repeat_index=repeat_index,
        symbol=symbol.value,
        metrics=metrics,
        execution_cost=_make_cost(
            device=device,
            wall_seconds=wall,
            gpu_count=gpu_count,
            compile_seconds=compile_sec,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute one AXIOM diagnostic probe.")
    parser.add_argument("--action", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--case-id", default="case_cli")
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args()

    fault = get_fault_config(args.state)
    obs = execute_action(
        action_id=args.action,
        fault=fault,
        seed=args.seed,
        device_str=args.device,
        case_id=args.case_id,
        repeat_index=args.repeat,
    )
    print(obs.model_dump_json())


if __name__ == "__main__":
    main()
