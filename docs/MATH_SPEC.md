# Mathematical Specification — Project AXIOM

**Status:** Draft v0.1 (2026-12-07). Governing formal model prior to calibration and solver implementation.

---

## 1. Problem Formulation: Active Hypothesis Testing with Optimal Stopping

We model computational validation of a heterogeneous distributed workload as a **Partially Observable Markov Decision Process (POMDP)** with a static latent state during diagnosis and an explicit optimal-stopping decision.

### 1.1 State Space and Prior

Let $\mathcal{F} = \lbrace f_0, f_1, \dots, f_{M-1} \rbrace$ be a finite set of mutually exclusive system states partitioned into:
- **Healthy states** $\mathcal{F}_{\text{healthy}} \subset \mathcal{F}$ (including distinct benign numerical/performance variation regimes), and
- **Fault states** $\mathcal{F}_{\text{fault}} = \mathcal{F} \setminus \mathcal{F}_{\text{healthy}}$.

For the initial controlled benchmark, $M = 16$ ($\log_2 16 = 4.0$ bits of initial entropy under a uniform prior $b_0(f) = 1/16$). We also evaluate non-uniform, operationally realistic priors (e.g., high healthy prevalence $P(F \in \mathcal{F}_{\text{healthy}}) = 0.90\text{–}0.99$) to measure operational false-positive rates and escalation behavior.

The belief state at step $t$ is a probability distribution $b_t \in \Delta(\mathcal{F})$ over $\mathcal{F}$, conditioned on the interaction history $h_t = (a_0, y_0, \dots, a_{t-1}, y_{t-1})$.

### 1.2 Experimental Action Space and Repeatability Semantics

Let $\mathcal{A} = \lbrace a_0, \dots, a_{K-1} \rbrace$ ($K = 24$ initially) be the set of diagnostic actions across the execution hierarchy (L0–L4) and heterogeneous hardware targets $E \in \mathcal{E}$.

Crucially, actions are partitioned by **repeatability semantics**:
1. **Deterministic (`once`):** Actions whose execution on fixed reference inputs produces a deterministic outcome given $F$ (e.g., fixed-seed CPU FP64 check, deterministic causal-mask invariant). Repeating a deterministic action yields **zero new information** and is excluded from the admissible set $A(h_t)$ once executed:
   ```math
   a \in \mathcal{A}_{\text{det}} \cap \{a_0, \dots, a_{t-1}\} \implies a \notin A(h_t).
   ```
2. **Stochastic / Resampled (`repeatable`):** Actions whose outcome varies conditionally independently across fresh executions or fresh random input/timing draws given $F$ (e.g., intermittent async CUDA stream race probe, straggler/jitter timing probe, randomized shape/seed differential test). These remain in $A(h_t)$ up to a per-action repetition cap $r_{\max}(a)$.

Separating $\mathcal{A}_{\text{det}}$ and $\mathcal{A}_{\text{rep}}$ prevents a naive POMDP solver from hallucinating infinite information by repeating a deterministic test, while preserving repeated-sampling power for intermittent faults.

### 1.3 Observation Channel and Belief Update

Executing action $a \in A(h_t)$ in environment $E$ yields a raw telemetry record $z_t$ (numerical error norms, latency, memory delta, compile count, rank divergence, exit status) mapped deterministically by an independent verifier to an observation $Y_t \in \mathcal{Y}_a$.

In the **discrete calibrated channel**, $\mathcal{Y}_a$ is a small finite alphabet (typically $|\mathcal{Y}_a| \in \lbrace 2, 3, 4 \rbrace$, e.g., `PASS`, `BORDERLINE`, `FAIL`, `ERROR`), and the empirical observation channel is:

```math
P(Y = y \mid F = f, A = a, E).
```

To prevent zero-probability Bayesian collapse ($0/0$) on rare tail events, empirical counts $N_{f,a,y}$ are smoothed with a symmetric Dirichlet / Jeffreys prior $\alpha_0 > 0$ (default $\alpha_0 = 0.5$):

```math
\hat{P}(Y = y \mid f, a, E) = \frac{N_{f,a,y} + \alpha_0}{\sum_{y' \in \mathcal{Y}_a} (N_{f,a,y'} + \alpha_0)}.
```

We also maintain a **continuous likelihood model** (e.g., heavy-tailed Student-$t$ or KDE on $\log(E_{\text{rel}} + \epsilon)$ and wall-clock ratios) on the raw metrics so we can measure the **discretization information loss** between raw telemetry and discrete bins.

Under conditional independence of distinct observations given $F$, the Bayesian posterior update after observing $Y = y$ from action $a$ is:

```math
b^{a, y}(f) = \frac{b(f) \, P(Y = y \mid f, a, E)}{\sum_{f' \in \mathcal{F}} b(f') \, P(Y = y \mid f', a, E)}.
```

*Cross-action correlation check:* During calibration we explicitly measure empirical conditional mutual information $I(Y_{a_i}; Y_{a_j} \mid F)$ between action pairs sharing inputs. Pairs with material residual correlation are either decoupled with independent input seeds or modeled jointly so belief updates do not double-count evidence.

---

## 2. Dual Cost Accounting

Every experimental step $t$ logs two strictly separated cost vectors:

1. **Execution Cost** $c_{\text{exec}}(a)$:
   - Measured wall-clock seconds, active CPU-seconds, active GPU-seconds per device, compilation time, and host-to-host transfer time.
   - Converted into a scalar **shadow economic cost** $c(a)$ (in normalized USD-equivalent units) using explicit, frozen reference rates (e.g., `$1.50/GPU-hr` for RTX 4090-class compute, `$0.50/GPU-hr` for MPS, `$0.10/CPU-core-hr`, plus an explicit latency opportunity-cost weight $\lambda_{\text{time}} \cdot \Delta t$). Because all Phase 1–2 compute is local, shadow rates make local efficiency results directly interpretable in economic terms without claiming actual cloud spend.
2. **Agent / Planner Overhead Cost** $c_{\text{inf}}(t)$:
   - For algorithmic planners: planner CPU milliseconds.
   - For LLM agents: input/output tokens, reasoning tokens, API wall-clock latency, and published API dollar cost.

This separation allows every experiment to report **two curves**:
- **Pure Compute Efficiency** (execution cost only, compared directly against the mathematical bound $V^*(b_0)$), and
- **Total Economic Efficiency** ($c_{\text{exec}} + c_{\text{inf}}$, capturing the full real-world cost of an autonomous investigator).

---

## 3. Terminal Decisions, Asymmetric Loss, and Emergent Escalation

At any belief $b$, the investigator may stop and choose a terminal decision $d \in \mathcal{D}$:
- `ACCEPT` — certify workload healthy (no defect / benign variation),
- `DIAGNOSE(f)` for each $f \in \mathcal{F}_{\text{fault}}$ (or remediation-equivalence class `CLASS(m)`),
- `ESCALATE` — declare evidence insufficient under the remaining budget and hand off to human/deeper investigation.

The **terminal decision risk** is:

```math
R(b) = \min_{d \in \mathcal{D}} \sum_{f \in \mathcal{F}} b(f) \, L(d, f).
```

### Baseline Asymmetric Loss Matrix $L(d, f)$ (Normalized Cost Units)

| True state $f$ \ Decision $d$ | `ACCEPT` | `DIAGNOSE(f)` (exact) | `DIAGNOSE(f')` (wrong fault, same cluster) | `DIAGNOSE(f')` (wrong fault, other cluster) | `ESCALATE` |
| --- | :---: | :---: | :---: | :---: | :---: |
| $f \in \mathcal{F}_{\text{healthy}}$ | $0$ | — | $L_{\text{FP}} = 15$ | $L_{\text{FP}} = 15$ | $L_{\text{esc}} = 8$ |
| $f \in \mathcal{F}_{\text{fault}}$ (silent numerical/correctness) | $L_{\text{FN,crit}} = 100$ | $0$ | $L_{\text{mis,near}} = 20$ | $L_{\text{mis,far}} = 40$ | $L_{\text{esc}} = 10$ |
| $f \in \mathcal{F}_{\text{fault}}$ (performance/resource) | $L_{\text{FN,perf}} = 50$ | $0$ | $L_{\text{mis,near}} = 15$ | $L_{\text{mis,far}} = 30$ | $L_{\text{esc}} = 10$ |

*Why this matters:* Because $0 < L_{\text{esc}} < L_{\text{FP}} < L_{\text{mis}} < L_{\text{FN}}$, **escalation is not an ad-hoc heuristic**. Whenever remaining ambiguity between faults cannot be resolved for less than $L_{\text{esc}}$ (e.g., two empirically unidentifiable states or an exhausted budget), minimizing $V(b)$ automatically selects `ESCALATE` rather than gambling on a wrong diagnosis.

---

## 4. Governing Bellman Equation and Solver Architecture

Let $s_t = (b_t, u_t, B_t)$ be the augmented belief state where $u_t \subseteq \mathcal{A}_{\text{det}}$ tracks already-executed deterministic actions and $B_t \ge 0$ is the remaining execution budget (or horizon $H_t$). The optimal total expected cost (execution cost plus terminal risk) satisfies:

```math
V(b, u, B) = \min \left\{ R(b),\; \min_{\substack{a \in A(u) \\ c(a) \le B}} \left[ c(a) + \sum_{y \in \mathcal{Y}_a} P(y \mid b, a) \, V\left(b^{a, y},\, u \cup (\{a\} \cap \mathcal{A}_{\text{det}}),\, B - c(a)\right) \right] \right\}
```

with base case $V(b, u, B) = R(b)$ when no admissible action satisfies $c(a) \le B$.

### 4.1 Certified Reference Solver ($V^*$)

Because $\Delta(\mathcal{F})$ is 15-dimensional for $M=16$, naive state-space discretization is infeasible. We exploit three structural properties of AXIOM: (i) static latent state $F$, (ii) small observation alphabets $|\mathcal{Y}_a| \le 4$, and (iii) short effective horizon under budget $B$ (typically $4\text{–}8$ actions).

We compute **certified bounds** $[V_{\text{LB}}(b_0), V_{\text{UB}}(b_0)]$ via:
1. **Exact Branch-and-Bound AND-OR Belief-Tree Search (for small horizons / restricted action subsets):**
   - Admissible lower bound at any belief node: the **Full-Information / Clairvoyant Lower Bound** or **QMDP / Fast Informed Bound (FIB)**, tightened by one-step exact lookahead.
   - Upper bound: best valid policy found (e.g., rollout or point-based policy).
   - Prunes any action branch whose lower bound exceeds the incumbent upper bound.
2. **Point-Based Value Iteration (PBVI / SARSOP-style $\alpha$-vector backups)** on reachable beliefs for longer horizons, paired with Monte Carlo evaluation on held-out calibration/test splits to verify empirical upper bounds.

Whenever $V_{\text{UB}} - V_{\text{LB}} \le \epsilon_{\text{tol}}$, we have a **mathematically certified reference optimum** against which all policies and agents are measured.

---

## 5. Information-Theoretic Channel Diagnostics

Once $P(Y \mid F, A, E)$ is empirically estimated from calibration, we compute the structural properties of the experimental universe before running policy comparisons:

1. **Pairwise KL Divergence Matrix** per action:

   ```math
   D_{ij}(a) = D_{\text{KL}}\left(P(\cdot \mid f_i, a) \,\|\, P(\cdot \mid f_j, a)\right)
   ```

2. **Chernoff Information** between any two hypotheses under action $a$:

   ```math
   C(f_i, f_j; a) = -\min_{\lambda \in [0, 1]} \log \sum_{y \in \mathcal{Y}_a} P(y \mid f_i, a)^\lambda P(y \mid f_j, a)^{1-\lambda}
   ```
3. **Unidentifiability Detection:** Pairs $(f_i, f_j)$ with $\max_{a \in \mathcal{A}} C(f_i, f_j; a) \approx 0$ are empirically indistinguishable under $\mathcal{A}$ (and should force `ESCALATE` unless a new discriminating action is engineered).
4. **Action Redundancy & Cost Dominance:** Action $a'$ is strictly dominated if another action $a$ achieves $c(a) \le c(a')$ and Blackwell-dominates (or empirically dominates on pairwise Chernoff information across all fault pairs) $a'$.

---

## 6. Competing Investigative Policies

All policies share the **exact same blinded execution interface** and stopping budget:

| Policy ID | Description | Selection / Stopping Rule |
| --- | --- | --- |
| `P0_STATIC` | Conventional diagnostic runbook | Fixed pre-ordered sequence of standard checks; stops on threshold trigger |
| `P1_GREEDY_IG` | Cost-normalized Shannon information gain | $\arg\max_a \frac{I(F; Y \mid b, a)}{c(a)}$; stops when $\max_a I/c < \tau$ or $R(b) < \tau_R$ |
| `P2_EVSI` | Myopic Expected Value of Sample Information | $\arg\max_a \frac{R(b) - \mathbb{E}_Y[R(b^{a,Y})]}{c(a)}$ (with tie-break to IG/cost when 1-step EVSI $= 0$) |
| `P3_EC2` | Equivalence-Class Edge Cut (Golovin–Krause) | Maximizes expected cut weight across *differently-actioned* hypothesis equivalence classes per unit cost |
| `P4_AXIOM_ROLLOUT` | Decision-theoretic $k$-step lookahead + rollout | Approximates Bellman backup with depth-$k$ tree search and base-policy rollout value |
| `P5_OPT_REF` | Reference POMDP Solver ($V^*$) | Certified optimal policy on the calibrated channel |
| `P6_LLM_AGENT` | Frontier coding/reasoning agent (Phase 3) | Blinded tool access to the identical action API (evaluated both with and without cost hints / belief ledger) |

---

## 7. Open-World Extension: OOD Detection and Executable Knowledge

To bridge the closed-world laboratory to open-world autonomous validation (Doc 1):

### 7.1 Out-of-Distribution / Novel-Fault Trigger
Track the log marginal likelihood of the observed history under the closed-world model:

```math
\log P(y_{0:t-1} \mid a_{0:t-1}) = \sum_{\tau=0}^{t-1} \log \sum_{f \in \mathcal{F}} b_\tau(f) P(y_\tau \mid f, a_\tau).
```
When the posterior predictive $p$-value falls below threshold $\alpha_{\text{ood}}$ (meaning *no* state in $\mathcal{F}$ explains the evidence), the planner flags `NOVEL_FAULT_SUSPECTED` and invokes the open-world Experimentalist + Adversarial Verifier.

### 7.2 Formalizing Recursive Self-Improvement
When an open-world investigation discovers a new causal mechanism and compiles it into an independently verified deterministic test $a_{\text{new}}$:
- **Institutional memory** updates priors $b_0$ or heuristic ordering over the *existing* action set $\mathcal{A}$.
- **Executable knowledge** expands the action set $\mathcal{A}' = \mathcal{A} \cup \lbrace a_{\text{new}} \rbrace$ (and hypothesis set $\mathcal{F}'$). By Bellman monotonicity over an expanded action set:

  ```math
  V^*_{\mathcal{A}'}(b) \le V^*_{\mathcal{A}}(b) \quad \forall b \in \Delta(\mathcal{F}),
  ```
  with strict inequality whenever $a_{\text{new}}$ achieves higher Chernoff separation per unit cost than existing actions on previously unseen related failures.

---

## 8. Falsifiable Research Hypotheses

| ID | Hypothesis | Primary Quantitative Metric |
| --- | --- | --- |
| **H1** | Decision-theoretic planning (`P4_AXIOM_ROLLOUT`) outperforms Greedy IG/cost (`P1`) when loss $L(d,f)$ is asymmetric and healthy-variation controls exist. | Total expected cost $c_{\text{exec}} + L(d,f)$ and false-positive rate on held-out cases |
| **H2** | Hierarchical workload reduction (L4 → L0/L1) dominates flat full-step diagnosis in cost efficiency. | Verified resolution rate vs. cumulative execution cost curve (Pareto AUC) |
| **H3** | Frontier LLM agents (`P6`) exhibit a measurable, structured efficiency gap relative to $V^*$ (`P5`)—diagnosable into over-testing, cost insensitivity, and stopping miscalibration. | Ratio $\mathbb{E}[\text{Cost}(\pi_{\text{LLM}})] / V^*(b_0)$ and decomposition into execution vs. terminal-risk loss |
| **H4** | Providing structured belief updates and calibrated cost feedback narrows the LLM-to-$V^*$ gap. | Paired cost reduction between raw agent and AXIOM-assisted agent on identical blinded cases |
| **H5** | Adversarial verification reduces false conclusions and unsound mitigations on open-world faults. | False-certification rate and causally verified repair rate |
| **H6** | Compiled executable knowledge ($A \cup \lbrace a_{\text{new}} \rbrace$) lowers future resolution cost more reliably than natural-language incident memory on unseen related faults. | Held-out resolution cost and latency across sequential fault waves |

All comparative claims will use paired evaluations across identical blinded cases with cluster-bootstrapped 95% confidence intervals (clustered by fault family) and strictly separated calibration vs. evaluation seeds.
