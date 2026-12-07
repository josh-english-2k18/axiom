# Benchmark Specification — 16-Fault × 24-Action Controlled Laboratory

**Status:** Draft v0.1 (2026-12-07). Defines the Phase 1–2 controlled benchmark, workload architecture, independent oracles, blinding contract, and adaptive calibration protocol.

---

## 1. Subject Workload: Miniature Frontier Training Stack

The subject workload is a clean, self-contained PyTorch decoder-only Transformer (GPT-style) with a custom Triton kernel option, structured so every layer of the validation hierarchy (L0–L4) executes the **same underlying model code** with deterministic synthetic data.

### Workload Profiles

| Profile | Layers | $d_{\text{model}}$ | Heads | Seq Len (aligned / unaligned) | Approx. Params | Purpose |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `micro` | 4 | 256 | 4 | 128 / 131 | ~3.5M | Fast L0–L4 calibration & solver development |
| `small` | 12 | 512 | 8 | 256 / 263 | ~38M | Realistic memory/compute/Inductor/DDP validation |

### Validation Hierarchy (L0–L4)

| Level | Scope | Typical Target Duration |
| :---: | --- | --- |
| **L0** | Individual mathematical operation (GEMM, Softmax, LayerNorm, RoPE, Scaled Dot-Product Attention) | 1–50 ms |
| **L1** | Custom Triton kernel forward + backward (aligned and non-aligned shapes) | 5–250 ms |
| **L2** | Single Transformer block forward + backward + gradient check | 50 ms–1 s |
| **L3** | Complete single-GPU training step (forward, loss, backward, AdamW step, checkpoint save/load) | 0.2–5 s |
| **L4** | 2-GPU DDP distributed training segment (`cuda_ddp2`, NCCL AllReduce across 10–25 steps) | 2–30 s |

---

## 2. The 16-State Fault Universe ($\mathcal{F}$)

Designed with **3 healthy-variation controls** and **13 realistic silent/ambiguous faults** grouped into **4 confusable symptom clusters**. Every cluster produces overlapping high-level observations so no single coarse metric separates all states.

### Cluster 0 — Healthy Controls (No Defect; Optimal Decision = `ACCEPT`)

| ID | State Name | Mechanism | Observable Appearance | Determinism |
| --- | --- | --- | --- | --- |
| `F00` | `healthy_clean` | Nominal FP32/BF16 execution | Baseline numerical envelope and throughput | Deterministic (numeric) / low jitter |
| `F01` | `healthy_precision_var` | Benign TF32/BF16 or Inductor fusion rounding difference vs. FP32/MPS | Measurable tensor divergence ($10^{-3}\text{–}10^{-2}$ rel err) that remains inside calibrated precision envelope and converges normally | Deterministic |
| `F02` | `healthy_perf_jitter` | Benign transient warmup / host scheduling contention | Short-lived 15–30% step latency spike on early steps without sustained rank skew or numerical error | Stochastic |

### Cluster 1 — Silent Numerical & Kernel Precision Faults (Critical Correctness)

| ID | State Name | Mechanism | Observable Appearance | Hierarchy Visibility | Determinism |
| --- | --- | --- | --- | --- | --- |
| `F03` | `silent_grad_corrupt` | Sparsely flips/scales a small subset (0.5–2%) of gradient elements in one linear layer during backward | Forward pass is exact; step-1 loss looks normal; multi-step convergence silently degrades | L2, L3, L4 | Deterministic (seeded) |
| `F04` | `accum_precision_defect` | Forces FP16 intermediate accumulation (instead of FP32) inside attention/LayerNorm reduction | Near-normal on small/well-conditioned tensors; gradual numerical drift and variance explosion on longer sequences or deeper steps | L0, L2, L3, L4 | Deterministic |
| `F05` | `triton_tile_boundary` | Off-by-one / missing mask guard on final tile in custom Triton kernel | **Exact on power-of-2 shapes** (e.g., `seq_len=128`); silently corrupts tail elements on non-aligned shapes (e.g., `seq_len=131`) | L1 (unaligned), L2–L3 (unaligned) | Deterministic |
| `F06` | `softmax_scale_defect` | Subtle scaling/stability bug in attention logit scaling (e.g., wrong $1/\sqrt{d_k}$ exponent or missing max subtraction on extreme inputs) | Softmax still sums to 1; average loss looks plausible initially; fails high-precision reference and metamorphic scaling invariant | L0, L2, L3 | Deterministic |

### Cluster 2 — Forward-Clean / State & Structural Faults (Critical Correctness)

| ID | State Name | Mechanism | Observable Appearance | Hierarchy Visibility | Determinism |
| --- | --- | --- | --- | --- | --- |
| `F07` | `causal_mask_leak` | Off-by-one causal mask allows token $t$ to attend to token $t+1$ | Training loss drops *suspiciously fast* (looks "better"!); caught immediately by causal-leakage metamorphic invariant (perturbing future tokens alters past logits) | L0, L2, L3 | Deterministic |
| `F08` | `backward_only_defect` | Custom autograd backward drops residual or mis-transposes a weight gradient | **100% bitwise exact forward pass**; fails finite-difference / FP64 autograd gradient check and stalls learning | L1, L2, L3 | Deterministic |
| `F09` | `optimizer_state_corrupt` | AdamW second-moment buffer `exp_avg_sq` corrupted/zeroed on selected parameter tensors | Step-1 forward & backward gradients are exact; instability appears after multiple optimizer steps or after step $k$ | L3, L4 | Deterministic |
| `F10` | `checkpoint_restore_drift` | Checkpoint save/load silently omits optimizer step counter or RNG/scheduler state | Continuous training is exact; post-resume trajectory diverges from uninterrupted reference | L3 (resume check) | Deterministic |

### Cluster 3 — Compiler & Asynchronous Execution Faults (Correctness + Performance)

| ID | State Name | Mechanism | Observable Appearance | Hierarchy Visibility | Determinism |
| --- | --- | --- | --- | --- | --- |
| `F11` | `inductor_fusion_bug` | Fault active *only* under compiled execution (`torch.compile` Inductor path); eager mode is clean | Eager checks pass 100%; compiled forward/backward diverges beyond healthy fusion envelope | L2–L3 (compiled only) | Deterministic |
| `F12` | `async_stream_race` | Missing CUDA stream synchronization between producer op and consumer buffer | **Intermittent** numerical discrepancy ($p \approx 0.25\text{–}0.50$ per run); single replay may pass cleanly; exposed by repeated identical replays | L1, L2, L3 | **Stochastic** |
| `F13` | `recompile_storm` | Dynamic shape/guard thrashing triggers repeated `torch.compile` recompilations across steps | Severe throughput drop & low GPU utilization; numerical outputs remain 100% correct | L3, L4 | Deterministic |

### Cluster 4 — Distributed Multi-GPU & Resource Faults

| ID | State Name | Mechanism | Observable Appearance | Hierarchy Visibility | Determinism |
| --- | --- | --- | --- | --- | --- |
| `F14` | `ddp_allreduce_defect` | Rank-1 gradient contribution silently scaled/dropped or stale before/after collective sync | Single-GPU L0–L3 checks pass 100%; 2-GPU DDP ranks drift or diverge from single-GPU equivalent batch | L4 (`cuda_ddp2` only) | Deterministic |
| `F15` | `straggler_or_mem_leak` | Persistent rank-1 stall or retained computation graph causing growing VRAM / periodic GC stalls | Global 2-GPU throughput drops ~30% (looks similar to `F02` and `F13` at aggregate level); separated by per-rank timing & memory-slope telemetry | L3 (mem), L4 (rank timing) | Low-variance stochastic |

*(Note: during Phase 1 calibration, we may split `straggler_rank` and `memory_leak` if we want to drop one redundant control or expand to 17–18 states; keeping $M=16$ cleanly gives exact 4.0-bit uniform entropy for the initial study.)*

---

## 3. The 24-Action Experimental Library ($\mathcal{A}$)

Actions span all 5 hierarchy levels (L0–L4) and all 5 verified lab targets (`mac_cpu_fp64`, `mac_mps`, `linux_cpu_fp64`, `cuda_gpu0`, `cuda_ddp2`).

| ID | Action Name | Level | Target | Repeatability | What It Measures / Tests |
| --- | --- | :---: | --- | :---: | --- |
| `A00` | `inv_softmax_norm` | L0 | `cuda_gpu0` | `once` | Analytical softmax normalization, monotonicity, and extreme-logit stability |
| `A01` | `inv_causal_leakage` | L0 | `cuda_gpu0` | `once` | Metamorphic check: perturb token $t+1$, measure $\max |\Delta \text{logits}_{\le t}|$ |
| `A02` | `inv_scaling_linearity` | L0 | `cuda_gpu0` | `once` | Metamorphic check: input/temperature scaling invariance on attention & linear ops |
| `A03` | `ref_op_fp64_linux` | L0 | `linux_cpu_fp64` vs `cuda_gpu0` | `once` | High-precision FP64 reference comparison for core ops ($E_{\text{rel}}$, max abs err) |
| `A04` | `ref_op_fp64_mac` | L0 | `mac_cpu_fp64` vs `cuda_gpu0` | `once` | Cross-ISA ARM64 FP64 reference check for core ops |
| `A05` | `diff_op_mps_vs_cuda` | L0 | `mac_mps` vs `cuda_gpu0` | `once` | Cross-vendor GPU differential check (Apple Metal 4 vs. NVIDIA Ada) |
| `A06` | `kernel_fwd_aligned` | L1 | `cuda_gpu0` | `once` | Custom Triton kernel forward vs. PyTorch reference on aligned shape (`seq=128`) |
| `A07` | `kernel_fwd_unaligned` | L1 | `cuda_gpu0` | `once` | Custom Triton kernel forward vs. PyTorch reference on unaligned shape (`seq=131`) |
| `A08` | `kernel_bwd_gradcheck` | L1 | `cuda_gpu0` | `once` | Finite-difference / FP64 autograd gradient check on kernel backward |
| `A09` | `kernel_repeat_determinism` | L1 | `cuda_gpu0` | `repeatable` | 5× back-to-back identical replays checking bitwise/near-bitwise consistency (catches `F12`) |
| `A10` | `block_fwd_fp64_diff` | L2 | `cuda_gpu0` vs `linux_cpu_fp64` | `once` | Single Transformer block forward pass ($E_{\text{rel}}$, layer-wise error, cosine sim) |
| `A11` | `block_bwd_grad_cosine` | L2 | `cuda_gpu0` vs `linux_cpu_fp64` | `once` | Single Transformer block backward gradients (per-parameter cosine sim, max rel err, sparsity of corrupt elements) |
| `A12` | `block_unaligned_bwd` | L2 | `cuda_gpu0` vs `linux_cpu_fp64` | `once` | Transformer block forward + backward on unaligned sequence length (`seq=131`) |
| `A13` | `block_eager_vs_inductor` | L2 | `cuda_gpu0` | `once` | Differential check between eager and `torch.compile(backend="inductor")` on identical block inputs |
| `A14` | `block_high_cond_stress` | L2 | `cuda_gpu0` vs `linux_cpu_fp64` | `once` | High-condition-number / large-dynamic-range input stress test (exposes FP16 accumulation defects) |
| `A15` | `step_single_grad_audit` | L3 | `cuda_gpu0` | `once` | Full single training step inspecting gradient norm distribution and per-tensor outlier kurtosis |
| `A16` | `step_multi_opt_drift` | L3 | `cuda_gpu0` vs `linux_cpu_fp64` | `once` | 10-step AdamW trajectory comparing parameter & optimizer-moment drift (`m`, `v`) against FP64 reference |
| `A17` | `step_checkpoint_resume` | L3 | `cuda_gpu0` | `once` | Run 5 steps + save + reload + 5 steps vs. uninterrupted 10-step run (catches `F10`) |
| `A18` | `step_compile_telemetry` | L3 | `cuda_gpu0` | `once` | `torch._dynamo.utils.counters` recompilation count & graph break audit across 8 steps (catches `F13`) |
| `A19` | `step_memory_profile` | L3 | `cuda_gpu0` | `once` | Peak & post-step allocated VRAM slope across 10 steps (catches activation/buffer retention) |
| `A20` | `step_repeat_race_probe` | L3 | `cuda_gpu0` | `repeatable` | Repeated randomized-timing step replay measuring run-to-run output divergence (catches `F12`) |
| `A21` | `ddp_grad_rank_parity` | L4 | `cuda_ddp2` | `once` | 2-GPU DDP post-AllReduce parameter/gradient parity between rank 0 and rank 1 AND vs. single-GPU equivalent batch (catches `F14`) |
| `A22` | `ddp_per_rank_timing` | L4 | `cuda_ddp2` | `repeatable` | Per-rank compute vs. NCCL barrier/AllReduce wait breakdown across 10 steps (separates `F02`, `F13`, `F15`) |
| `A23` | `ddp_segment_convergence` | L4 | `cuda_ddp2` | `repeatable` | 25-step 2-GPU distributed training segment checking loss trajectory, throughput, and memory envelope |

---

## 4. Independent Five-Oracle Verification Contract

Every action output is graded by deterministic code under `src/axiom/oracles/` into structured metrics and discrete observation symbols:

1. **Analytical Oracle:** Exact mathematical invariants (e.g., $\max |\sum_j p_{ij} - 1| < 10^{-5}$, zero NaN/Inf, gradient-shape consistency).
2. **High-Precision Reference Oracle:** Relative L2 error $E_{\text{rel}} = \frac{\|x - \hat{x}\|_2}{\|\hat{x}\|_2 + \epsilon}$, max absolute error, and gradient cosine similarity against `linux_cpu_fp64` / `mac_cpu_fp64`.
3. **Differential Oracle:** Cross-backend (`mac_mps` vs. `cuda_gpu0`), cross-compiler (eager vs. Inductor), and cross-rank (rank 0 vs. rank 1) agreement compared against calibrated healthy envelopes.
4. **Metamorphic Oracle:** Future-token perturbation invariance (causal mask), scaling invariance, and uninterrupted-vs-resumed checkpoint equivalence.
5. **Statistical Oracle:** Multi-step loss-trajectory z-scores, throughput percentiles, and VRAM growth slope calibrated against `F00`–`F02` healthy baselines.

---

## 5. Strict Blinding & Anti-Leakage Contract

1. **Module Isolation:** `src/axiom/faults/` is imported *only* by the outer experiment harness (`src/axiom/harness/runner.py`). Static AST tests (`tests/test_smoke.py`) verify `src/axiom/planner/` and `src/axiom/agents/` never import `axiom.faults`.
2. **Opaque Case Handles:** Each evaluation episode receives a random UUID `case_id` (e.g., `case_7f9a3c12`). The fault injector binds `case_id -> fault_spec` in an external runner-only store.
3. **Sanitized Telemetry:** Returned `Observation` payloads contain only structured numeric measurements, discretized symbols, sanitized profiler counts, and execution cost breakdowns—never fault names, injector file paths, or ground-truth tags.
4. **Holdout Seed Split:**
   - **Calibration split:** seeds `1000–1999` (used to estimate healthy envelopes and $P(Y \mid F, A, E)$).
   - **Validation/Dev split:** seeds `2000–2499` (used for solver & heuristic tuning).
   - **Frozen Evaluation split:** seeds `3000–3999` (untouched until architecture freeze).

---

## 6. Adaptive Calibration Protocol

Rather than blindly executing 100 identical runs for deterministic L0 ops, calibration is **stratified and uncertainty-driven**:

1. **Stage 1 — Healthy Envelope Calibration (`F00`, `F01`, `F02`):**
   Run all 24 actions on healthy configurations across diverse calibration seeds/shapes to establish baseline numerical error distributions, healthy throughput jitter, and empirical execution cost $c(a)$ on both MacBook and `lambda-vector-ai`.
2. **Stage 2 — Adaptive Fault Channel Calibration (`F03`–`F15`):**
   - Deterministic actions (`once`): execute $n = 15\text{–}25$ distinct calibration seeds/inputs per $(f, a)$ pair (if zero variance across first 10 distinct inputs, cap early with recorded Wilson confidence interval).
   - Stochastic / timing / intermittent actions (`repeatable`): execute $n = 60\text{–}100$ runs per $(f, a)$ pair until the maximum 95% Jeffreys credible interval half-width on $\hat{P}(Y = y \mid f, a)$ drops below $\delta = 0.08$.
3. **Stage 3 — Channel Audit (Before Running Any Policies):**
   Compute the full pairwise Chernoff information matrix, flag any unidentifiable fault pairs or cost-dominated actions, and check residual conditional correlation $I(Y_{a_i}; Y_{a_j} \mid F)$. Freeze the calibrated channel manifest (`experiments/channel_v1.json`) with Git SHA and hardware provenance.
