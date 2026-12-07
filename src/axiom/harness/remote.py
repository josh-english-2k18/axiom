"""Remote SSH dispatcher for executing AXIOM diagnostic actions on lambda-vector-ai.

Uses key-authenticated non-interactive SSH against the dedicated remote AXIOM venv
(/home/josh/files/projects/axiom/.venv), returning parsed sanitized Observation objects.
"""

from __future__ import annotations

import os
import subprocess
import time

from axiom.core.models import Observation

REMOTE_HOST = os.environ.get("AXIOM_REMOTE_HOST", "lambda-vector-ai")
REMOTE_ROOT = os.environ.get("AXIOM_REMOTE_ROOT", "/home/josh/files/projects/axiom")
REMOTE_PYTHON = f"{REMOTE_ROOT}/.venv/bin/python"


def dispatch_remote_action(
    *,
    action_id: str,
    state_id: str,
    seed: int,
    device: str = "cuda:0",
    case_id: str = "case_remote",
    repeat_index: int = 0,
    timeout_seconds: int = 240,
) -> Observation:
    """Run one action on lambda-vector-ai via SSH and return its sanitized Observation."""
    remote_cmd = (
        f"cd {REMOTE_ROOT} && PYTHONPATH=src {REMOTE_PYTHON} -m axiom.harness.runner "
        f"--action {action_id} --state {state_id} --seed {seed} "
        f"--device {device} --case-id {case_id} --repeat {repeat_index}"
    )
    ssh_cmd = [
        "/usr/bin/ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=10",
        REMOTE_HOST,
        remote_cmd,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        ssh_cmd, check=False, capture_output=True, text=True, timeout=timeout_seconds
    )
    roundtrip = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Remote action {action_id} failed on {REMOTE_HOST} (rc={proc.returncode}): "
            f"{proc.stderr[-600:]}"
        )
    # Last non-empty JSON line is the Observation payload
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    obs = Observation.model_validate_json(lines[-1])
    # Record SSH dispatch/transfer overhead separately from device compute time
    overhead = max(0.0, roundtrip - obs.execution_cost.wall_seconds)
    obs.execution_cost.transfer_seconds = overhead
    return obs
