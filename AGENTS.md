# Repository Operating Rules — Project AXIOM

Scope: `/Users/josh/files/projects/axiom` and its descendants.

## 1. Epistemic and Experimental Integrity

- **Agents are never the final arbiters of correctness.** Every diagnostic claim, remediation, or compiled regression test must be validated by an independent, deterministic execution oracle (`src/axiom/oracles/`).
- **Strict blinding boundary:** Code under `src/axiom/planner/` and `src/axiom/agents/` must **never** import from `src/axiom/faults/`, read fault manifests, inspect ground-truth labels, or infer fault identity from file paths, exception strings, or case IDs. All cases use randomized opaque identifiers (`case_id`).
- **Separate calibration from evaluation:** Never evaluate investigative policies on the exact random seeds or input tensors used to calibrate $P(Y \mid F, A, E)$.
- **Separate fact, hypothesis, and uncalibrated estimate:** Never report simulated or illustrative numbers as empirical measurements.

## 2. Dual Cost Accounting

- Every experimental step and investigation ledger records **compute execution cost** (measured wall-clock time, CPU/GPU time, compilation overhead, transfer time, and shadow dollar-equivalent at explicit reference rates) **separately** from **agent inference cost** (tokens, latency, API dollar cost).
- Both pure compute optimality (against $V^*$) and total economic cost (compute + inference) must be reproducible from raw run logs.

## 3. Heterogeneous Lab Hygiene

- Keep macOS (`arm64`) and Linux (`x86_64`) virtual environments strictly separate; never copy `.venv` trees across hosts.
- On `lambda-vector-ai`, check live GPU utilization and active processes before submitting workloads. Do not interrupt existing jobs, alter system Python, modify driver/boot/power settings, or enable GPU unlock.
- Never commit credentials, SSH keys, private paths with secrets, or bulk raw tensor dumps into Git.

## 4. Reproducibility

- Pin seeds, software versions, hardware metadata, and Git SHA in every calibration and evaluation manifest.
- Keep unit tests fast and runnable locally on CPU without requiring GPUs (`pytest`). Mark GPU/remote integration tests explicitly with pytest markers (`@pytest.mark.cuda`, `@pytest.mark.mps`, `@pytest.mark.remote`).
