# Campaign 1 (Exploratory) — Empirical Calibration, Chernoff Audit, and Policy Shootout vs. $V^*$

> **Experimental Status: EXPLORATORY (Historical Baseline).**
> During Campaign 1, instrumentation defects (`A18` Dynamo counter, `A22` DDP barrier), solver caching (`solver.py`), and loss-scale / rollout parameters were discovered and iteratively refined (see [DEVELOPMENT_DISCOVERY_LEDGER.md](DEVELOPMENT_DISCOVERY_LEDGER.md)). All Campaign 1 artifacts are preserved immutably as exploratory evidence; confirmatory hypothesis testing is performed separately under pre-registered frozen configurations in Campaign 2.

**Date:** 2026-12-07
**Lab Hardware:** Apple MacBook Pro (M4 Max, 40-core GPU / Metal 4, 128 GiB RAM) + Linux GPU workstation (Threadripper PRO 3995WX + 2× NVIDIA RTX 4090, CUDA 13.0, Triton 3.8.0, NCCL 2.30.7).

---

## 1. Empirical Observation Channel Calibration (4,016 Physical Runs)

- **Dual RTX 4090 (Linux):** 3,696 physical runs across all 16 states (`F00`–`F15`) × 24 actions (`A00`–`A23`), including 400 persistent 2-GPU DDP/NCCL runs (`A21`–`A23`) in 4m53s (plus 80 re-calibrated `A18` runs after fixing a cumulative process-wide `torch._dynamo` counter bug caught automatically by the Chernoff audit).
- **Apple M4 Max MPS (macOS):** 320 physical runs (`A04` and `A05`, 5–6 ms mean wall time).
- **Frozen heterogeneous channel artifact:** [experiments/channel_heterogeneous_v1.json](../experiments/channel_heterogeneous_v1.json).

### Information-Theoretic Channel Audit
- **Unidentifiable cross-decision pairs ($C < 0.05$):** **0** (`min pairwise Chernoff = 0.3159 nats`).
- **Empirically cost-dominated actions (3):**
  - `A00` (7 ms) dominated by `A02` (4 ms)
  - `A06` (7 ms CUDA) dominated by `A04` (6 ms MacBook M4 Max)
  - `A20` (41 ms L3 race probe) dominated **41×** by `A09` (1 ms L1 kernel determinism probe)

---

## 2. Three-Regime Paired Policy Shootout (400 Episodes Each)

Full structured output: [experiments/campaign1_report.json](../experiments/campaign1_report.json).

### Regime 1 — Uniform Prior, Tight Escalation (`L_esc = 8–10`, 4.0 bits)
Certified $V^*(H=3, |A|=21)$: `LB = 8.073`, `UB = 8.076` (gap `0.003`).

| Policy | Total Cost | 95% CI | Exec Cost | Term Loss | Steps | Exact Acc | Escalate | FP | FN |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0_STATIC` | 7.958 | [7.378, 8.485] | 0.763 | 7.195 | 9.48 | 30.0% | 67.0% | 2.7% | 0.0% |
| `P1_GREEDY_IG` | 7.729 | [7.107, 8.372] | 2.309 | 5.420 | 8.75 | 45.2% | 53.2% | 2.7% | 0.0% |
| `P2_EVSI` | **6.879** | [6.308, 7.419] | 0.959 | 5.920 | 7.04 | 40.0% | 58.2% | 2.7% | 0.0% |
| `P3_EC2` | 9.443 | [8.536, 10.389] | 4.598 | 4.845 | 8.44 | 56.5% | 37.8% | 16.4% | 0.0% |
| `P4_AXIOM_ROLLOUT` | 7.231 | [6.556, 7.870] | 0.836 | 6.395 | 5.87 | 38.8% | 58.8% | 2.7% | 0.0% |
| `P5_OPT_REF(H=3)` | 7.695 | [6.957, 8.391] | 0.355 | 7.340 | 2.29 | 22.0% | 78.0% | 0.0% | 0.0% |

### Regime 2 — Uniform Prior, Production Risk (`L_esc = 40–50`, `L_FN_crit = 500`)
Certified $V^*(H=3, |A|=21)$: `LB = 38.068`, `UB = 38.070` (gap `0.002`).

| Policy | Total Cost | 95% CI | Exec Cost | Term Loss | Steps | Exact Acc | Escalate | FP | FN |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0_STATIC` | 34.069 | [31.303, 36.753] | 0.819 | 33.250 | 11.17 | 33.2% | 63.7% | 4.5% | 0.0% |
| `P1_GREEDY_IG` | 29.555 | [26.216, 33.080] | 3.730 | 25.825 | 9.82 | 51.7% | 43.8% | 7.9% | 0.0% |
| `P2_EVSI` | 30.599 | [28.008, 33.683] | 2.649 | 27.950 | 8.09 | 43.2% | 54.8% | 2.2% | 0.0% |
| `P3_EC2` | 27.090 | [24.104, 30.239] | 7.215 | 19.875 | 9.93 | 62.0% | 33.2% | 13.5% | 0.0% |
| `P4_AXIOM_ROLLOUT` | **26.776** | [23.541, 30.078] | 5.776 | 21.000 | 9.13 | 59.8% | 36.0% | 9.0% | 0.0% |
| `P5_OPT_REF(H=3)` | 35.949 | [31.681, 39.942] | 1.449 | 34.500 | 2.97 | 27.0% | 72.0% | 0.0% | 0.0% |

### Regime 3 — Operational Prior (85% Healthy / 15% Fault, Production Risk)
Certified $V^*(H=3, |A|=21)$: `LB = 32.001`, `UB = 32.002` (gap `0.001`).

| Policy | Total Cost | 95% CI | Exec Cost | Term Loss | Steps | Exact Acc | Escalate | FP | FN |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0_STATIC` | 34.664 | [25.386, 45.074] | 0.864 | 33.800 | 11.88 | 72.0% | 22.2% | 0.0% | 32.9% |
| `P1_GREEDY_IG` | 26.682 | [22.517, 31.662] | 0.870 | 25.812 | 5.92 | 46.0% | 53.0% | 0.3% | 4.3% |
| `P2_EVSI` | 24.846 | [22.959, 27.052] | 1.146 | 23.700 | 4.87 | 43.5% | 56.2% | 0.0% | 0.0% |
| `P3_EC2` | 22.521 | [17.192, 29.028] | 8.746 | 13.775 | 9.79 | 82.2% | 16.2% | 0.0% | 8.6% |
| `P4_AXIOM_ROLLOUT` | **21.606** | [16.098, 28.042] | 5.931 | 15.675 | 8.47 | 80.0% | 18.0% | 0.0% | 11.4% |
| `P5_OPT_REF(H=3)` | 30.697 | [23.975, 38.571] | 0.797 | 29.900 | 3.00 | 39.0% | 59.0% | 0.0% | 8.7% |

---

## 3. Live Blinded Hardware Evaluation (`seed=3200+`, Production Risk)

Full auditable ledgers: [experiments/live_blinded_p4_prod_eval.json](../experiments/live_blinded_p4_prod_eval.json).

- **13 / 13 (100.0%) exact causal diagnosis across every fault (`F03`–`F15`)** on live 2× RTX 4090 hardware using untouched evaluation seeds (`3200+`), with **0% false positives**, **0% false negatives**, and **0% misdiagnoses** (14/16 exact overall).
- Fast L0–L2 faults (`F03`–`F08`, `F12`) resolved in **0.08–0.52 s** (`$0.00004–$0.00025` shadow USD), including automatically repeating `A09` 3× to isolate the intermittent CUDA stream race `F12`.
- L3–L4 faults (`F09`–`F11`, `F13`–`F15`) resolved in **6.76–8.16 s** (`$0.0058–$0.0065` shadow USD), automatically triggering AdamW drift (`A16`), checkpoint resume (`A17`), Inductor diff (`A13`), Dynamo telemetry (`A18`), 2-GPU DDP parity (`A21`), and VRAM leak + 2-GPU pre-sync straggler skew (`A19` + `A22`).
- `F01` (healthy precision variation) was cleanly **`ACCEPT`**ed despite `A14:BORDERLINE`; `F00`/`F02` escalated at `max_steps=12` due to the pilot `n=10` Jeffreys smoothing floor (`0.5/12 = 4.2%`) relative to `L_FN = 500`.
