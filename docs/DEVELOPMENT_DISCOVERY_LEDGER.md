# Development Discovery Ledger — Project AXIOM (2026-12-07)

**Status:** Preserved historical research artifact (exploratory Phase 1 / Campaign 1).

During the initial implementation and exploratory calibration of Project AXIOM, five concrete methodological, hardware, and mathematical defects were exposed *by the validation framework and cross-checks themselves*, rather than by manual code inspection alone. We preserve them here as an auditable record of early recursive scientific refinement.

---

## Discovery I — PyTorch MPS Implicit FP64 Transfer Failure
- **Where observed:** Local Apple M4 Max MPS harness verification (`A10`, `A00`, `A02`).
- **Initial symptom:** Clean FP32 execution on `mps` returned `OutcomeSymbol.ERROR` (`RuntimeError: Undefined type Double`).
- **Causal mechanism:** PyTorch's `.to(device="mps", dtype=torch.float32)` on an FP64 CPU tensor attempts device placement before downcasting; symmetrically, `.to(device="cpu", dtype=torch.float64)` on an MPS tensor attempts FP64 upcasting on Metal (which lacks FP64 support).
- **Fix & verification:** Enforced explicit two-stage transfer ordering (`.to(dtype=...).to(device=...)` CPU→MPS and `.to(device="cpu").to(dtype=torch.float64)` MPS→CPU) in `runner.py` and `verifiers.py`, plus FP64 preservation in `rmsnorm_reference`. All MPS probes subsequently passed (`rel_l2 ~ 4.9e-8` for FP32, `3.8e-4–7.0e-3` for healthy FP16).

## Discovery II — Cumulative `torch._dynamo` Counter Instrumentation Defect
- **Where observed:** Information-theoretic **Chernoff identifiability audit** after the first 3,696-run calibration sweep on `lambda-vector-ai`.
- **Initial symptom:** Single-shot test of `A18` (`step_compile_telemetry`) cleanly separated `F00` (1 frame) from `F13` (8 frames). However, after the batched calibration sweep, `ChannelDiagnostics` automatically flagged `(F00, F13)` and `(F02, F13)` as **unidentifiable** (`C = 0.0124`) and marked `A18` as strictly cost-dominated by `A00`.
- **Causal mechanism:** `torch._dynamo.utils.counters["frames"]["total"]` is process-cumulative and is *not* cleared by `torch._dynamo.reset()`. Earlier `A13` Inductor compiles incremented the global counter past the failure threshold before `A18` executed, causing `A18` to emit `FAIL` for all 16 states.
- **Fix & verification:** Cleared `torch._dynamo.utils.counters` and computed explicit frame deltas (`frames_after - frames_before`). Re-calibrating `A18` restored full identifiability across all 117 cross-decision pairs (`0` unidentifiable pairs, `min C = 0.3159 nats`).

## Discovery III — Collective Synchronization Destroys Diagnostic Information (DPI)
- **Where observed:** Live 2× RTX 4090 DDP + NCCL verification of `A22` (`ddp_per_rank_timing`) on `F15` (35 ms persistent rank-1 straggler).
- **Initial symptom:** Measuring total training step time per rank yielded `rank0 = 44.68 ms`, `rank1 = 44.30 ms` (**skew ratio = `1.008×`**), virtually indistinguishable from healthy `F00` (`1.006×`) and transient warmup `F02` (`1.006×`).
- **Causal mechanism:** DDP overlaps and synchronizes NCCL AllReduce inside `loss.backward()`, imposing a barrier $Y_0 \approx Y_1 \approx \max(T_0, T_1) + C$. By the **Data Processing Inequality**, this many-to-one transformation destroys diagnostic mutual information $\mathcal{D}_{\text{barrier}} = I(F; (T_0, T_1) \mid Y)$.
- **Fix & verification:** Separated pre-AllReduce local forward/data compute time from backward+collective wait time. Observed rank skew jumped from **`1.008×` to `13.23×`** (`2.94 ms` vs `38.93 ms`) while clean `F00` stayed `1.045×` and transient `F02` stayed `1.15×`. Motivated Study 1 (Empirical Diagnostic Information Loss).

## Discovery IV — Asymmetric Jeffreys Smoothing Bias Under Unequal Calibration Counts
- **Where observed:** Early stratified calibration on Apple M4 Max MPS where `F00` received $n=5$ runs and `F15` received $n=25$ runs on `A04`.
- **Initial symptom:** Two states with identical 100%-`PASS` outcomes exhibited spurious Chernoff divergence `C = 0.0302` instead of `0.0`.
- **Causal mechanism:** Fixed additive smoothing $\hat{P}(y \mid f, a) = (N + \alpha_0)/(n_{f,a} + |\mathcal{Y}_a|\alpha_0)$ yields different smoothed probabilities (`5.5/7 = 0.786` vs `25.5/27 = 0.944`) solely due to unequal denominators $n_{f,a}$.
- **Fix & verification:** Enforced equal per-action counts across states in Campaign 1 (restoring exact `0.0` Chernoff on identical states) and motivated symmetric per-action / hierarchical Empirical-Bayes treatment in Study 2 (Square-Root Adaptive Calibration).

## Discovery V — Fail-High Transposition-Table Bug & Economic Metareasoning Bottleneck
- **Where observed:** Comparing `ReferencePOMDPSolver` (`P5_OPT_REF`) theoretical upper bound (`UB = 7.137`) against empirical Monte Carlo replay (`8.760`), alongside planner CPU wall-time spikes in `P4_AXIOM_ROLLOUT`.
- **Causal mechanism:**
  1. In branch-and-bound search, initializing `best_ub = min(risk, alpha_cap)` caused fail-high pruned nodes to cache `best_action = None` (false stop) whenever `node_lb == alpha_cap == best_ub`.
  2. Uncached rollout lookahead spent hundreds of milliseconds to minutes of CPU planning time choosing between millisecond GPU probes—a textbook **economic metareasoning** inversion ($c_{\text{plan}} \gg c_{\text{exec}}$).
- **Fix & verification:** Separated incumbent `best_ub = risk` from `cutoff = min(best_ub, alpha_cap)` and cached only exact values strictly below `alpha_cap`. Cross-checked `ReferencePOMDPSolver` against exact brute-force dynamic programming to 8 decimal places (`5.34352075` exact match) and verified 2,000-episode empirical convergence (`5.453`, 95% CI `[5.178, 5.716]`). Vectorized EC2 edge cuts (`0.2 ms`) and memoized Bellman lookahead.
