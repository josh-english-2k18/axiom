"""Adaptive calibration driver for estimating empirical P(Y | F, A, E) and action costs c(a).

Executes batched calibration sweeps on local (MacBook CPU/MPS) or remote
(lambda-vector-ai CUDA/Triton/2-GPU DDP) targets, saves frozen channel manifests
(JSON), and outputs information-theoretic channel diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from axiom.core.benchmark import BENCHMARK_ACTIONS, BENCHMARK_STATES
from axiom.core.models import (
    DEFAULT_OUTCOME_ALPHABET,
    ActionSpec,
    ExecutionCost,
    HierarchyLevel,
    Repeatability,
)
from axiom.faults.injector import get_fault_config
from axiom.harness.runner import execute_action
from axiom.planner.channel import ObservationChannel


def run_local_calibration_sweep(
    *,
    state_ids: list[str],
    action_specs: list[ActionSpec],
    device: str = "cuda:0",
    det_reps: int = 5,
    stoch_reps: int = 20,
    ddp_reps: int = 3,
    ddp_stoch_reps: int = 6,
    compile_reps: int = 3,
    base_seed: int = 1000,
    verbose: bool = True,
) -> tuple[ObservationChannel, dict[str, dict[str, float]]]:
    """Run a stratified calibration sweep directly on the current host.

    Uses `det_reps` distinct calibration seeds for fast ONCE actions, `stoch_reps`
    for fast REPEATABLE actions, `compile_reps` for heavy Inductor/Dynamo compile
    actions (A13, A18), and `ddp_reps` / `ddp_stoch_reps` for 2-GPU DDP actions
    (A21-A23). Measures empirical wall-clock & shadow USD costs per action.
    """
    num_a = len(action_specs)
    num_f = len(state_ids)
    max_o = max(len(a.outcome_alphabet) for a in action_specs)
    counts = np.zeros((num_a, num_f, max_o), dtype=np.float64)
    wall_samples: dict[str, list[float]] = {a.action_id: [] for a in action_specs}
    shadow_samples: dict[str, list[float]] = {a.action_id: [] for a in action_specs}

    symbol_to_idx = {sym: i for i, sym in enumerate(DEFAULT_OUTCOME_ALPHABET)}
    t_start = time.perf_counter()

    ddp_jobs: list[dict[str, object]] = []
    action_to_idx = {a.action_id: i for i, a in enumerate(action_specs)}
    state_to_idx = {sid: i for i, sid in enumerate(state_ids)}

    for a_idx, spec in enumerate(action_specs):
        if spec.level == HierarchyLevel.L4:
            reps = ddp_stoch_reps if spec.repeatability == Repeatability.REPEATABLE else ddp_reps
            for f_idx, sid in enumerate(state_ids):
                for r in range(reps):
                    ddp_jobs.append(
                        {
                            "action": spec.action_id,
                            "state": sid,
                            "seed": base_seed + f_idx * 100 + r,
                        }
                    )
            continue

        # Equal sample size across all states within each action prevents asymmetric
        # Jeffreys-smoothing bias between deterministic and stochastic states.
        if spec.action_id in ("A13", "A18"):
            reps = compile_reps
        elif spec.repeatability == Repeatability.REPEATABLE:
            reps = stoch_reps
        else:
            reps = det_reps

        total_runs_action = 0
        for f_idx, sid in enumerate(state_ids):
            fault = get_fault_config(sid)
            for r in range(reps):
                seed = base_seed + f_idx * 100 + r
                obs = execute_action(
                    action_id=spec.action_id,
                    fault=fault,
                    seed=seed,
                    device_str=device,
                    case_id=f"cal_{a_idx}_{f_idx}_{r}",
                    repeat_index=r,
                )
                y_idx = symbol_to_idx[obs.symbol]
                counts[a_idx, f_idx, y_idx] += 1.0
                wall_samples[spec.action_id].append(obs.execution_cost.wall_seconds)
                shadow_samples[spec.action_id].append(obs.execution_cost.shadow_usd)
                total_runs_action += 1
        if verbose:
            mean_w = float(np.mean(wall_samples[spec.action_id]))
            mean_s = float(np.mean(shadow_samples[spec.action_id]))
            print(
                f"[cal] {spec.action_id} ({spec.name:24s}) done | runs={total_runs_action:3d} | "
                f"mean_wall={mean_w:.3f}s | mean_shadow=${mean_s:.6f}",
                flush=True,
            )

    if ddp_jobs:
        if verbose:
            print(f"[cal] Launching persistent 2-GPU DDP batch ({len(ddp_jobs)} L4 runs)...", flush=True)
        worker_path = Path(__file__).with_name("ddp_worker.py")
        with (
            tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as spec_f,
            tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as out_f,
        ):
            spec_path = spec_f.name
            out_path = out_f.name
            json.dump(ddp_jobs, spec_f)
        try:
            env = os.environ.copy()
            env.setdefault("NCCL_P2P_DISABLE", "1")
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                str(worker_path),
                "--batch-spec",
                spec_path,
                "--out",
                out_path,
            ]
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600, env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"Batch DDP calibration failed: {proc.stderr[-800:]}")
            ddp_results = json.loads(Path(out_path).read_text(encoding="utf-8"))
            for item in ddp_results:
                aid = str(item["action"])
                sid = str(item["state"])
                sym = str(item["symbol"])
                w_sec = float(item["wall_seconds"])
                cost = ExecutionCost.from_measurements(
                    wall_seconds=w_sec, gpu_seconds=2.0 * w_sec, gpu_count=2
                )
                counts[action_to_idx[aid], state_to_idx[sid], symbol_to_idx[sym]] += 1.0
                wall_samples[aid].append(w_sec)
                shadow_samples[aid].append(cost.shadow_usd)
            if verbose:
                for spec in action_specs:
                    if spec.level == HierarchyLevel.L4 and wall_samples[spec.action_id]:
                        mw = float(np.mean(wall_samples[spec.action_id]))
                        ms = float(np.mean(shadow_samples[spec.action_id]))
                        print(
                            f"[cal] {spec.action_id} ({spec.name:24s}) done | "
                            f"runs={len(wall_samples[spec.action_id]):3d} | "
                            f"mean_wall={mw:.3f}s | mean_shadow=${ms:.6f}",
                            flush=True,
                        )
        finally:
            for p in (spec_path, out_path):
                if os.path.exists(p):
                    os.unlink(p)

    # Set planning cost c(a) from empirical shadow USD (normalized so cheapest L0 = 0.05 units,
    # keeping exact relative cost ratios between L0/L1/L2/L3/L4 measured on real hardware!)
    cost_stats: dict[str, dict[str, float]] = {}
    calibrated_specs: list[ActionSpec] = []
    min_shadow = min(max(float(np.mean(v)), 1e-9) for v in shadow_samples.values())
    for spec in action_specs:
        mw = float(np.mean(wall_samples[spec.action_id]))
        ms = float(np.mean(shadow_samples[spec.action_id]))
        p95w = float(np.percentile(wall_samples[spec.action_id], 95))
        cost_stats[spec.action_id] = {
            "mean_wall_seconds": mw,
            "p95_wall_seconds": p95w,
            "mean_shadow_usd": ms,
        }
        emp_cost = max(0.05, 0.05 * (ms / min_shadow))
        calibrated_specs.append(spec.model_copy(update={"nominal_cost": round(emp_cost, 4)}))

    channel = ObservationChannel.from_counts(
        state_ids=state_ids,
        action_specs=calibrated_specs,
        counts=counts,
        alpha=0.5,
        metadata={
            "device": device,
            "det_reps": det_reps,
            "stoch_reps": stoch_reps,
            "ddp_reps": ddp_reps,
            "ddp_stoch_reps": ddp_stoch_reps,
            "compile_reps": compile_reps,
            "base_seed": base_seed,
            "total_calibration_wall_seconds": round(time.perf_counter() - t_start, 2),
            "cost_stats": cost_stats,
        },
    )
    return channel, cost_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AXIOM empirical channel calibration.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--det-reps", type=int, default=5)
    parser.add_argument("--stoch-reps", type=int, default=20)
    parser.add_argument("--ddp-reps", type=int, default=3)
    parser.add_argument("--ddp-stoch-reps", type=int, default=6)
    parser.add_argument("--compile-reps", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument(
        "--actions",
        default="ALL",
        help="Comma-separated action IDs or ALL (default: ALL)",
    )
    parser.add_argument(
        "--states",
        default="ALL",
        help="Comma-separated state IDs or ALL (default: ALL)",
    )
    parser.add_argument("--out", required=True, help="Output JSON path for calibrated channel")
    args = parser.parse_args()

    state_ids = (
        [s.state_id for s in BENCHMARK_STATES]
        if args.states == "ALL"
        else [s.strip() for s in args.states.split(",")]
    )
    action_specs = (
        list(BENCHMARK_ACTIONS)
        if args.actions == "ALL"
        else [a for a in BENCHMARK_ACTIONS if a.action_id in set(args.actions.split(","))]
    )

    ch, _ = run_local_calibration_sweep(
        state_ids=state_ids,
        action_specs=action_specs,
        device=args.device,
        det_reps=args.det_reps,
        stoch_reps=args.stoch_reps,
        ddp_reps=args.ddp_reps,
        ddp_stoch_reps=args.ddp_stoch_reps,
        compile_reps=args.compile_reps,
        base_seed=args.base_seed,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ch.save_json(out_path)

    healthy_ids = {s.state_id for s in BENCHMARK_STATES if s.is_healthy}
    diag = ch.diagnostics(healthy_state_ids=healthy_ids)
    print("\n=== CHANNEL DIAGNOSTICS ===")
    print(json.dumps(diag.model_dump(), indent=2))


if __name__ == "__main__":
    main()
