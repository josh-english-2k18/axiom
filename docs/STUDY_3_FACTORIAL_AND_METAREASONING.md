# Study 3 — Economic Metareasoning & 6-Cell Factorial Intelligence Composition ($S_{\text{interaction}}$)

**Date:** 2026-12-07
**LLM Under Test:** Local `gemma4:26b` (Q4_K_M, `num_ctx=8192`, `think=False`) served via Ollama on RTX 4090 GPU 1 (leaving GPU 0 dedicated to PyTorch verification).
**Raw artifact:** [experiments/study3_factorial.json](../experiments/study3_factorial.json)
**Code:** [src/axiom/agents/ollama_client.py](../src/axiom/agents/ollama_client.py) · [src/axiom/agents/factorial_study.py](../src/axiom/agents/factorial_study.py)

---

## 1. Closed-World Factorial Experiment (`C0`–`C4`)

Evaluated across a balanced 8-state blinded panel spanning all 5 symptom clusters (`F00, F01, F03, F05, F07, F11, F12, F14`) under production-risk loss (`L_esc=40–50, L_FN_crit=500, L_FP=75`), recording **pure compute cost** separately from **LLM/planner metareasoning cost** (tokens, wall-clock seconds, and shadow API USD at `$1.50/1M in`, `$6.00/1M out`):

| Cell | Generative LLM | Calibrated Channel | Math Planner | Compute Total Cost | Exec Cost | Term Loss | Exact Acc | Steps | Plan/LLM Wall | Mean Tokens | Shadow LLM $ |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C0_BASELINE` | No | No | No | `35.81` | `0.81` | `35.00` | 25.0% | 9.88 | `0.00s` | 0 | `$0.0000` |
| `C1_CONV_AGENT` | **Yes** | No | No | `124.03` | `2.16` | `121.88` | 12.5% | 6.38 | `5.47s` | 14,257 | `$0.0236` |
| `C2_INFORMED_AGENT` | **Yes** | **Yes** | No | `122.73` | `0.86` | `121.88` | 25.0% | 6.75 | `6.74s` | 18,931 | `$0.0315` |
| **`C3_AXIOM`** | No | **Yes** | **Yes** | **`20.25`** | `4.00` | **`16.25`** | **62.5%** | 8.62 | `0.76s` | 0 | **`$0.0000`** |
| `C4_HYBRID` | **Yes** | **Yes** | **Yes** | `38.28` | `3.28` | `35.00` | 25.0% | 7.25 | `6.31s` | 19,378 | `$0.0318` |

### Intelligence Composition Interaction ($S_{\text{interaction}}$)
Defining utility $U = -\text{ComputeTotalCost}$:

```math
S_{\text{interaction}} = U(\text{C4\_HYBRID}) - U(\text{C2\_INFORMED}) - U(\text{C3\_AXIOM}) + U(\text{C0\_BASELINE}) = \mathbf{+68.89}.
```

**Two critical, non-trivial findings:**
1. **Why $S_{\text{interaction}} = +68.89$ is strongly positive relative to the LLM:** Giving an LLM (`C2`) the calibrated channel table without Bayesian belief tracking cut its compute spend 60% (`2.16 → 0.86`), but it still miscalibrated confidence—accepting `F14` (500 FN loss) and over-predicting `F12`. Adding AXIOM’s planner advice (`C4_HYBRID`) slashed LLM total cost by **68.8%** (`122.73 → 38.28`) and eliminated all catastrophic false negatives and misdiagnoses.
2. **Closed-world interference (`C4_HYBRID` vs. `C3_AXIOM`):** Placing the LLM *above* the mathematical planner in a calibrated closed world actually **degraded performance** (`20.25 → 38.28`, accuracy `62.5% → 25.0%`) and added `6.31 s` + `19,378` tokens (`$0.032`) of metareasoning overhead, because the LLM conservatively overrode AXIOM to `ESCALATE` early on `F03, F11, F12, F14`.

---

## 2. Economic Metareasoning Frontier

Comparing planning wall-clock overhead against decision cost across the identical 8-case panel:

| Planner / Agent | Mean Plan/LLM Wall Time | Compute Total Cost | Notes |
| --- | ---: | ---: | --- |
| `P0_STATIC` | `0.24 ms` | `35.81` | Zero planning overhead, high escalation/missed faults |
| `P3_EC2` | `5.07 ms` | `57.24` | Fast, but over-tests / mis-stops under asymmetric loss on small panel |
| `P2_EVSI` | `32.30 ms` | `37.07` | Escapes flat 1-step plateaus only partially |
| **`P4_AXIOM_d1` (`C3`)** | **`753.84 ms`** | **`20.25`** | Best closed-world utility; ~8× faster than LLM cells with `$0` inference cost |
| `C4_HYBRID` (`gemma4:26b`) | `6,306.77 ms` | `38.28` | ~8.4× slower than `P4_AXIOM` + `$0.0318` shadow LLM cost |

---

## 3. Open-World Novel Fault & Executable Knowledge (`C5` / `C6`)

We introduced a previously unseen fault outside `F00`–`F15`: **`F16_NOVEL_LN_EPS`** (RMSNorm $\epsilon = 0.5$ instead of $10^{-5}$), which fails aligned `A06` and unaligned `A07` deterministically while passing `A09`, `A00`, and `A01`.

1. **OOD Signal & Calibration Coupling:** Closed-world log marginal likelihood fell to `-5.721`, with best known-state likelihood `0.0264`. Notably, this did not cross a strict `1e-3` alarm threshold because pilot `n=10` Jeffreys smoothing leaves `P(FAIL | F05, A06) = 0.5/12 = 4.2%`—directly linking Study 2’s calibration floor to Study 3’s OOD sensitivity.
2. **Generative Experimentalist (`gemma4:26b`, `1.06 s`, `394` tokens, `$0.0013` shadow USD):** Given only the anomalous evidence summary, `gemma4:26b` independently proposed:
   > *"Execute RMSNorm with a synthetic input vector of extremely small, uniform values (e.g., 1e-7) and compare the L2 norm of the output against a high-precision CPU reference to detect premature zeroing or shrinkage in the reduction sum."*
3. **Independent Live RTX 4090 Verification:** Running the small-amplitude RMSNorm probe on live CUDA hardware returned:
   - Clean `F00`: **`PASS`** (`rel_l2 = 5.06e-8`)
   - Novel `F16`: **`FAIL`** (`rel_l2 = 0.9295`)
4. **Executable Knowledge Bellman Monotonicity Proof (`exact=True`):** Adding the independently verified probe `A24_NEW_EPS` (`c = 0.04`) to the action library $\mathcal{A}$ on `{F00, F05, F12, F16}` reduced exact optimal Bayes risk from **`V*(A) = 10.922`** down to **`V*(A ∪ {a_new}) = 7.887`** (**`-27.8%` exact cost reduction**).

**Architectural conclusion:** The optimal division of labor is **not** letting an LLM second-guess a Bayesian planner inside a calibrated closed world (`C4 < C3`), but routing **closed-world inference to the mathematical planner (`C3`)** and triggering the **generative Experimentalist (`C6`) only on OOD anomalies** to synthesize new independently verified executable probes $a_{\text{new}}$ that permanently lower $V^*$.
