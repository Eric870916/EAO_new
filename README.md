# EAO Framework: Adversarial Co-evolution of Problems and Solvers

## 🚀 Overview
The **EAO Framework** is a research platform designed for the **Adversarial Co-evolution** of optimization problems and solvers. It creates a competitive cycle where:
- **Problem Generator**: Evolves difficult and deceptive landscapes to challenge the solvers.
- **Solver Generator**: Evolves robust algorithm strategies and configurations to overcome these landscapes.

---

## 🔄 The Adversarial Loop (`src/runner.py`)
The framework operates in two alternating phases:
1.  **Problem Evolution**: Fixed solvers, evolving landscapes (`ProblemChromosome`) to maximize difficulty.
2.  **Solver Evolution**: Fixed landscapes, evolving algorithm strategies (`SolverChromosome`) to minimize objective values.
3.  **Normalization**: Dynamic Min-Max scaling to stabilize performance comparison across diverse landscapes.

---

## 🧬 Architectural Components

### 1. Unified Problem Generation Engine (`src/problem_template/`)
Supports generating adversarial environments for different optimization domains:
- **SOP (Single-Objective)**: Rugged landscapes for scalar optimization.
- **MOP (Multi-Objective)**: Constrained landscapes (e.g., **DAS-CMOP**) with adjustable diversity and convergence barriers.
- **Automatic Truth Detection**: Includes built-in mechanisms to calculate precise theoretical optima (CPF/Global Optima) for performance benchmarking.

### 2. Self-Adaptive Solver Engine (`src/solver_template/`)
- **Strategy Evolution**: Instead of static parameters, the framework evolves the **algorithm's configuration** (mutation/crossover rates, selection pressure).
- **Adaptive Framework**: A bridge between legacy EA operators and the modern chromosome-based architecture.

### 3. Performance & Evaluation Layer (`src/evaluators/`)
- **Numba JIT**: High-speed evaluation of mathematical kernels.
- **Parallel Evaluators**: Multi-core support for simultaneous population processing.
- **Structured Logging**: Generation-level data export for detailed experimental analysis.

---

## 🎬 Code Trace Guide

| Feature | Key Files to Trace |
| :--- | :--- |
| **Main Orchestration** | `src/main.py`, `src/runner.py` |
| **Problem Logic** | `src/problem_template/` (`CMOP_generator.py`, `comp_problem_numba.py`) |
| **Solver Strategies** | `src/solver_template/` (`solver_chromosome.py`, `EA_self_adaptive_framework.py`) |
| **Fitness & Scaling** | `src/evaluators/evaluator.py` |
| **Visual Diagnostics** | `scratch/` (e.g., `plot_cmop.py`) |

---

## 🛠️ Project Evolution
1.  **Foundations**: Implementation of the adversarial loop and experimental logging.
2.  **Efficiency**: Performance overhaul with Numba and parallel processing.
3.  **Advanced Landscapes**: Integration of precision multi-objective generators and theoretical front detection.

---
*This framework provides a high-performance environment for studying the co-evolutionary dynamics of optimization.*

## Solver team benchmark validation

Run every saved round winner on all 30 CEC2014 functions or the archived randomly
sampled 10D/30D problem sets, with 30 independent runs per problem, then compare
teams with the archived reference results:

```powershell
py -3.15 -m src.benchmark run --experiment results\exp_2026-11-03_01-18-08 --dimension 10 --workers 2
```

See [validation/README.md](validation/README.md) for 30D experiments, checkpoints,
sampled suites (`--suite sampled`), resuming, output formats, and comparison rules.

### Optional L-SHADE initialization on Windows

Single-objective training defaults to `random_native`. The saved native team
contains one SG winner per round, including repeated genes. With
`--initial-solver lshade`, PG1 faces external S0, PG2 faces S1 and each later
PG faces the previous SG winner. After seven rounds the mixed team has eight
members. Numeric solver ID 1 denotes S0 in this team. Keep `config_dump.yaml`,
`rounds_summary.json` and `solver_team.json` together when moving a mixed run.
Legacy native summaries still load. Benchmark resume requires the original
source path and a matching manifest. Each training run has its own `main.log`.
Single-objective runs also write the actual FE and timing of each solver repeat.

```powershell
python -m src.main --config config/stage_b_smoke.yaml --seed 4862
python -m src.main --config config/stage_b_smoke.yaml --seed 4862 --initial-solver lshade
```

For external solver execution, the verified Windows environment used Python
3.10.22, NumPy 1.23.5, SciPy 1.13.1 and Numba 0.58.1. It used the
`pyade` package and `pyade_python-1.1.dist-info` metadata from a verified
legacy installation of the `pyade-python` distribution. A public installation
artifact with identical source bytes has yet to be verified. Partners with
access to that distribution can prepare a separate environment and run the
following check from the repository root. It validates the version and both
source hashes in `src/solver_template/external.py`. The implementation uses
NumPy's legacy `np.float` alias.

```powershell
python -c "from src.solver_template.external import load_external; print(load_external('lshade').apply)"
```

### Representatives for one completed CEC2014 team

```powershell
python -m src.benchmark representatives --experiment "results\<mixed-run>"
```

Supply one seven-round mixed run with 10D and 30D endpoints (30 functions,
30 runs per member, benchmark seed 2026). Find counts and per-instance choices
in `benchmark/representatives/` and full-team tables, p-values and win/tie/loss
counts in each dimension's `comparison_four_baselines/`. The lowest unrounded
mean wins each function, with exact ties going to the first manifest member.
All 30 errors of that member enter the two-sided unpaired rank-sum test against
CMA-ES, ES, JHSolver and SGA. Signs follow the team's mean error at unadjusted
alpha 0.05. A partial run reports completed dimensions and exits with status 1.
The separate `compare` command still evaluates all team prefixes and archived
references. Both report endpoint performance under nominal evaluation budgets.
