# Study 1 — Empirical Diagnostic Information Loss ($\mathcal{D}_v$) & Optimal Observability

**Date:** 2026-12-07
**Hardware:** `lambda-vector-ai` (2× NVIDIA RTX 4090, CUDA 13.0, NCCL 2.30.7, PyTorch 2.14.1+cu130)
**Raw artifact:** [experiments/study1_info_loss.json](../experiments/study1_info_loss.json)
**Code:** [src/axiom/observability/info_loss.py](../src/axiom/observability/info_loss.py) · [src/axiom/observability/study1_dpi.py](../src/axiom/observability/study1_dpi.py)

---

## 1. Research Question

For any computational transformation $X_{\text{post}} = g_v(X_{\text{pre}})$ inside a distributed PyTorch training graph, how many **actual bits of fault information** are destroyed by $g_v$, as measured by:

```math
\mathcal{D}_v = I(F; X_{\text{pre}} \mid X_{\text{post}}) = I(F; X_{\text{pre}}, X_{\text{post}}) - I(F; X_{\text{post}})
```

and where should a budget-constrained observability system place instrumentation nodes $S^* \subseteq V$ to maximize joint mutual information $I(F; X_S)$?

---

## 2. Measured Results on Live 1× and 2× RTX 4090 Executions

| Transformation $g_v$ | Faults Tested | $H(F)$ (bits) | $I(F; X_{\text{pre}})$ | $I(F; X_{\text{post}})$ | $\mathcal{D}_v$ Loss (bits) | 95% Bootstrap CI | Key Physical Observation |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **T1: Collective Barrier** (2×4090 DDP) | `F00, F02, F15` | 1.585 | 0.725 | 0.770* | **0.369** | [0.154, 0.600] | Mean rank skew collapsed from **`10.04×`** pre-sync to **`1.003×`** post-sync (`F00` post-sync = `1.011×`). |
| **T2: Gradient Averaging** (2×4090 DDP) | `F00, F03, F14` | 1.585 | 0.896 | 1.126* | **0.192** | [0.062, 0.402] | Pre-sync asymmetry (`0.918` vs `0.044`) isolates `F14`; post-sync averaged norm separates `F03` vs `F14` (`0.748` vs `0.962`). |
| **T3: Scalar Loss Reduction** (4090) | `F00, F03–F08` | 2.807 | 2.034 | 1.178 | **1.070** | [0.906, 1.279] | `F03` (`bwd rel_l2 = 1.80`) & `F08` (`0.53`) produce scalar loss deltas of only `2.1e-7` (**42.1% of bits lost**). |
| **T4: Forward-Only Projection** (4090) | `F00, F03–F08` | 2.807 | 2.034 | 1.327 | **0.707** | [0.601, 0.833] | Forward-only monitoring sees `3.8e-7` error on `F03`/`F08` (**34.7% of bits lost**). |
| **T5: Cumulative Telemetry** (4090) | `F00, F11, F13` | 1.585 | 0.918 | **0.000** | **0.918** | [0.918, 0.918] | Cumulative Dynamo counter (`15.0` vs `40.0` against threshold `5`) destroys **100% of diagnostic bits** (`0.0%` retained). |

*\*Two genuine empirical subtleties surfaced by the raw measurements:*
1. **Operational Threshold DPI vs. Quantile-Binning Leakage (T1):** Under an operational skew detector (`skew >= 1.5×`), T1 loses **100% of its `0.918` bits** (`10.04× → 1.003×`). Under unconstrained quantile binning, `F15`'s 25 ms sleep shrinks *relative* post-sync step variance (`1.003` vs `F00`'s `1.011`), leaking second-order variance information—demonstrating why operational alarm abstractions often lose *more* information than raw continuous telemetry.
2. **Non-Markov Projection Caution (T2):** Measuring only a 1D pre-sync ratio (`|norm(g0)/norm(g1) - 1|`) missed symmetric single-GPU corruption `F03`, whereas post-sync norm saw `F03` (`I(post) > I(pre)`). DPI strictly holds only when $X_{\text{pre}}$ is a sufficient parent representation (e.g. the full pair $(g_0, g_1)$).

---

## 3. Measured Pipeline Information Decay (Real RTX 4090 Bits)

Across the 7-state single-GPU fault universe (`F00, F03–F08`, $H(F) = 2.807$ bits):

| Pipeline Stage | Measured $I(F; X)$ (bits) | Share of $H(F)$ |
| --- | ---: | ---: |
| Full `(forward, backward)` tensor observables | **2.034 bits** | 72.5% |
| Backward gradient tensors only | **1.625 bits** | 57.9% |
| Forward logit tensors only | **1.327 bits** | 47.3% |
| Scalar training loss delta $|L - L_{\text{ref}}|$ | **1.178 bits** | 42.0% |

### Optimal Graph Probe Placement (`optimize_probe_placement`)
- Budget `0.15`: selects `["N_scalar_loss"]` (`1.178 bits`, 42.0% coverage)
- Budget `0.40`: selects `["N_fwd_logit_tensor"]` (`1.327 bits`, 47.3% coverage)
- Budget `0.50`: selects `["N_fwd_logit_tensor", "N_scalar_loss"]` (`1.631 bits`, 58.1% coverage)
- Budget `0.85`: selects `["N_scalar_loss", "N_joint_fwd_bwd"]` (**`2.249 bits`**, 80.1% coverage)
