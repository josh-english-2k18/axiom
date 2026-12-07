# Study 2 — Square-Root Adaptive Calibration Law & Confirmatory Phase-Transition Analysis

**Date:** 2026-12-07
**Raw artifact:** [experiments/study2_confirmatory.json](../experiments/study2_confirmatory.json)
**Code:** [src/axiom/planner/adaptive_cal.py](../src/axiom/planner/adaptive_cal.py) · [src/axiom/planner/study2_confirmatory.py](../src/axiom/planner/study2_confirmatory.py)

---

## 1. Square-Root Calibration Allocation Law

Given per-item downstream decision importance $w_i$, unit calibration cost $c_i$, smoothing denominator $\kappa_i = 2$, and calibration budget $B$:

```math
\min_{\{n_i \ge n_{\min}\}} \sum_i \frac{w_i}{n_i + \kappa_i} \quad \text{s.t.} \quad \sum_i c_i n_i \le B \implies n_i^*(\lambda) = \max\left(n_{\min},\; \sqrt{\frac{w_i}{\lambda c_i}} - \kappa_i\right).
```

### Empirical Allocation Plan at $B = 3{,}000$ Normalized Units
At the exact same calibration budget ($B = 3{,}000$), **uniform allocation** affords $n = 7$ reps/state across all 24 actions (predicted calibration risk `5909.0`), while **Square-Root Allocation** achieves predicted risk **`2367.4` (`59.9%` risk reduction)**:
- High-leverage, cheap probes (`A07`, `A01`, `A09`): **$n^* = 110,\; 107,\; 103$** reps/state
- Mid-tier structural probes (`A03`, `A08`, `A11`): **$n^* = 50,\; 48,\; 30$** reps/state
- Critical expensive L3/L4 boundary probes (`A19`, `A17`, `A21`, `A16`): **$n^* = 13,\; 12,\; 9,\; 8$** reps/state (14%–85% *more* samples than uniform $n=7$)
- Empirically dominated or low-leverage probes (`A06`, `A20`, `A22`, `A23`): automatically starved to **$n^* = 2$**

### Downstream Empirical Benchmark (Uniform vs. Square-Root vs. Empirical-Bayes)

| Calibration Budget $B$ | Strategy | Downstream Cost (Mean ± SD) | Resolution Rate | Notes |
| ---: | --- | :---: | ---: | --- |
| 1,500 | `Uniform_Jeffreys` | `34.25 ± 4.42` | 35.2% | Highest variance across calibration draws |
| 1,500 | `Sqrt_PerAction_Sym` | `33.21 ± 2.85` | **36.7%** | Symmetric across states within each action (zero smoothing bias) |
| 1,500 | `Sqrt_PerCell_Naive` | `32.67 ± 2.19` | 35.3% | Suffers unequal-$n$ Jeffreys smoothing bias |
| 1,500 | `Sqrt_PerCell_EmpBayes` | **`32.48 ± 1.88`** | 36.0% | Lowest cost & 2.35× lower variance than Uniform |
| 3,000 | `Uniform_Jeffreys` | `32.03 ± 2.32` | 33.9% | Wastes compute on dominated `A06`/`A20`/`A22`/`A23` |
| 3,000 | `Sqrt_PerAction_Sym` | `32.19 ± 3.77` | **38.1%** | +4.2 pp resolution vs Uniform at matched budget |
| 3,000 | `Sqrt_PerCell_EmpBayes` | `32.05 ± 1.70` | **38.0%** | +4.1 pp resolution with tightest stability (`±1.70`) |

---

## 2. Confirmatory Escalation Phase-Transition Curve (Exact Zero-Gap $V^*$)

Evaluated on the frozen heterogeneous channel (`300` paired episodes per scale, `max_steps=12`, exact Branch-and-Bound `ReferencePOMDPSolver` at $H=3$ across all 21 non-dominated actions):

| $L_{\text{esc}}$ (fault) | $L_{\text{FN,crit}}$ | Exact $V^*(H=3)$ | `P0_STATIC` | `P1_GREEDY_IG` | **`P4_AXIOM_ROLLOUT`** | `P4` Exec Cost | `P4` Exact Acc | `P4` Escalate |
| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0 | 50.0 | **`4.12`** (`exact=True`) | 4.39 | 6.05 | **3.73** | 0.57 | 38.7% | 59.3% |
| 10.0 | 100.0 | **`8.08`** (`exact=True`) | 8.32 | 8.85 | **6.55** | 0.81 | 42.7% | 55.7% |
| 25.0 | 250.0 | **`19.52`** (`exact=True`) | 18.46 | 17.17 | **14.70** | 2.00 | 47.0% | 52.3% |
| 50.0 | 500.0 | **`38.07`** (`exact=True`) | 36.39 | 29.98 | **25.46** | 5.58 | 63.7% | 31.0% |
| 100.0 | 1,000.0 | **`74.64`** (`exact=True`) | 70.70 | 58.36 | **50.71** | 7.88 | 64.0% | 28.7% |

**Key empirical findings:**
1. **Zero-gap certified optimality:** Every single $V^*(H=3)$ reference value across all 5 regimes achieved `LB == UB` (`exact=True`) after fixing the branch-and-bound lower-bound remainder term (`acc_lb + rem_lb`).
2. **Smooth economic phase transition:** Between $L_{\text{esc}} = 10$ and $L_{\text{esc}} = 50$, `P4_AXIOM_ROLLOUT` automatically shifts its execution budget nearly 7× (`0.81 → 5.58`), jumping from L0–L2 triage + escalation (`55.7%` escalate) to full L3/L4 isolation (`63.7%` exact, `31.0%` escalate).
3. **Dominance across every scale:** `P4_AXIOM_ROLLOUT` beats `P0_STATIC` by **15.0%–30.0%** and beats `P1_GREEDY_IG` by **13.1%–38.3%** at every single escalation scale tested.
