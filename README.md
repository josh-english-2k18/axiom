# Project AXIOM

**The Information Theory of Computational Validation**

An experimental architecture and mathematical laboratory for autonomous validation of heterogeneous distributed computations—measuring how close investigative policies and frontier AI agents come to the information-theoretic optimum for establishing computational correctness under resource budgets.

## Core Research Question

> Can an autonomous system establish trust in a heterogeneous distributed computation without the cost of establishing that trust overwhelming the value of the computation itself?

## Governing Formulation

We formulate computational validation as an **Active Hypothesis Testing POMDP** with optimal stopping:

$$V(b) = \min \left\{ R(b),\; \min_{a \in A(h)} \left[ c(a) + \mathbb{E}_{Y \sim P(\cdot \mid b, a)} \, V\!\left(b^{a, Y}\right) \right] \right\}$$

where $R(b) = \min_{d \in D} \sum_{f \in F} b(f) L(d, f)$ is the terminal decision risk across an asymmetric loss matrix $L(d, f)$ that explicitly includes an `ESCALATE` decision.

## Repository Map

- [AGENTS.md](AGENTS.md) — repository operating rules, blinding boundaries, and hardware safety constraints
- [docs/MATH_SPEC.md](docs/MATH_SPEC.md) — formal mathematical model, action semantics, solver bounds, and recursive learning formulation
- [docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md) — 16-fault × 24-action benchmark design, symptom clusters, calibration protocol, and blinding contract
- [docs/HARDWARE_INVENTORY.md](docs/HARDWARE_INVENTORY.md) — verified heterogeneous lab topology (Apple M4 Max + Linux dual RTX 4090)
- `src/axiom/`
  - `core/` — typed schemas for hypotheses, actions, observations, dual cost accounting (compute + inference), belief states, and evidence ledgers
  - `harness/` — reproducible local (macOS CPU/MPS) and remote (`lambda-vector-ai` CUDA/Triton/DDP) execution runners
  - `oracles/` — independent verification contracts (FP64 CPU reference, analytical, metamorphic, differential, statistical)
  - `faults/` — **isolated, blinded** fault-injection harness (never imported by investigator or agent modules)
  - `planner/` — posterior inference, Greedy IG/cost, EVSI, EC2, rollout planners, and bounded reference POMDP solver ($V^*$)
  - `agents/` — frontier-agent adapters, adversarial verification, and executable-knowledge compilation (Phase 3+)
- `tests/` — mathematical invariant tests, blinding-boundary tests, and unit tests

## Independence

This repository is an independent personal research project developed solely on personal hardware, accounts, and public/synthetic data, decoupled from Chronicle, Ninth Signal, and Xaede.
