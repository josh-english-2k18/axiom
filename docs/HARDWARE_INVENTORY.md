# Hardware Inventory — Project AXIOM Lab

**Verified:** 2026-12-07 ~10:23 PST (read-only discovery on both hosts; no jobs submitted or environments mutated).

---

## 1. Local Control & Reference Host — MacBook Pro (Apple Silicon)

| Property | Verified value |
| --- | --- |
| OS / kernel | macOS 26.6.2 (Build 25G83) / Darwin 25.6.0 `arm64` |
| SoC | Apple M4 Max |
| CPU | 16 cores (12 performance + 4 efficiency) |
| GPU | 40-core Apple GPU, Metal 4 support |
| Memory | 128 GiB Unified Memory (`137,438,953,472` bytes) |
| Python | `/opt/local/bin/python3` (3.12.12; MacPorts 3.10–3.14 also present) |
| Git | `/usr/bin/git` |
| Existing ML packages (global) | None in system/MacPorts Python (`torch`, `numpy`, `scipy` not globally installed) |

**Role in AXIOM:**
1. Independent **ARM64 CPU FP64** ground-truth reference backend.
2. Independent **Apple Metal / MPS** GPU backend (separate hardware, compiler, and driver stack from NVIDIA).
3. Orchestrator, POMDP planner/reference solver host, and evidence-ledger store.
4. Dedicated isolated Python environment to be created at `/Users/josh/files/projects/axiom/.venv`.

---

## 2. Remote GPU Workstation — `lambda-vector-ai`

| Property | Verified value |
| --- | --- |
| Host / access | `lambda-vector-ai` (`192.168.50.254` via Ed25519 SSH key) |
| OS / kernel | Ubuntu 24.04.5 LTS / Linux `7.0.0-44-generic x86_64` |
| CPU | AMD Ryzen Threadripper PRO 3995WX (64 cores / 128 threads, 1 socket, 1 NUMA node) |
| Memory | 251 GiB RAM (246 GiB available at inspection; 0 B swap used) |
| Disk | 3.5 TiB NVMe ext4 (2.2 TiB free, 33% used, 1% inodes) |
| GPUs | 2× NVIDIA GeForce RTX 4090 (Ada Lovelace, Compute Capability `8.9`, 128 SMs, 24,564 MiB VRAM each) |
| GPU Driver | `615.78.08` |
| PCIe Topology | GPU0 `0000:41:00.0` & GPU1 `0000:61:00.0`, PCIe Gen 4 ×16 max (Gen 1 at idle), `NODE` interconnect across PCIe Host Bridges within NUMA node 0 |
| GPU P2P Access | `can_device_access_peer(0, 1) = False`, `can_device_access_peer(1, 0) = False` (no NVLink; NCCL uses host-staged/SHM transport; GPU unlock remains disabled per host rules) |
| Live GPU State (10:23 PST) | Both GPUs idle: 0% utilization, 37°C / 36°C, 404 MiB / 17 MiB used, zero compute consumers, ComfyUI offline, zero Ollama models loaded |
| Systemd Health | 0 failed system units, 0 failed user units |
| Toolchain | Python 3.12.3, `uv 0.11.16`, `nvcc 13.4.92`, `git 2.43.0` |
| Proven PyTorch Stack on Host | Verified read-only via existing unrelated venv: `torch 2.13.0+cu130`, `triton 3.7.1`, `nccl (2, 29, 7)`, `bf16=True`, `numpy 2.5.2`, `scipy 1.18.1` |

**Role in AXIOM:**
1. Independent **x86-64 CPU FP64/FP32** reference backend.
2. **Single-GPU CUDA** backend (eager, `torch.compile` AOT eager / Inductor, custom Triton kernels, FP32 / TF32 / BF16 / FP16).
3. **2-GPU DDP + NCCL** distributed backend (realistic non-P2P PCIe host-staged collective communication).
4. Dedicated isolated AXIOM environment to be created under `/home/josh/files/projects/axiom/.venv` (never sharing or mutating `minimax-h3-20261027/.venv`).

---

## 3. Resulting Heterogeneous Matrix (Zero Cloud Spend Needed for Phase 1–2)

| Target ID | Host | Architecture | Precision / Execution Modes |
| --- | --- | --- | --- |
| `mac_cpu_fp64` | MacBook | Apple M4 Max ARM64 | FP64 analytical/ground-truth reference, FP32 |
| `mac_mps` | MacBook | Apple 40-core Metal 4 | FP32, FP16, BF16 (verify MPS op coverage) |
| `linux_cpu_fp64` | `lambda-vector-ai` | Threadripper PRO x86-64 | FP64 cross-ISA reference, FP32 |
| `cuda_gpu0` | `lambda-vector-ai` | RTX 4090 (SM 8.9) | Eager, Inductor, Triton; FP32, TF32, BF16, FP16 |
| `cuda_ddp2` | `lambda-vector-ai` | 2× RTX 4090 (PCIe NODE) | 2-rank DDP, NCCL 2.29.7 (host-staged / SHM) |

Cloud AMD ROCm hardware remains deferred until the NVIDIA + Apple Silicon calibration channel and reference POMDP solver establish the marginal diagnostic value of an additional accelerator vendor.
