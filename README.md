# Robotic Pick-and-Place BTSP: Computational Experiment Pipeline

This repository contains the computational pipeline used to generate the
experimental results (Sections 5–8) reported in:

> Giannakos, K., Tsakoumis, D., Koronakos, G., Plitsos, S., Eirinakis, P.,
> Vivo, G., & Nicotera, A. (2026). Optimising robotic pick-and-place
> operations and the application of RMS principles. *International Journal
> of Production Research*, 1–26.
> <https://doi.org/10.1080/00207543.2026.2738919>

The industrial dataset and system description are available separately at
[Zenodo](https://doi.org/10.5281/zenodo.17640037). This repository covers
the **computational/reproducibility pipeline only** — instance generation,
exact/heuristic/RL solution methods, and result aggregation — as a
companion to that dataset and to the industrial-framework implementation
referenced in the paper.

---

## Overview

The pipeline solves the **Bipartite Traveling Salesman Problem (BTSP)**
formulated in the paper for robotic Pick-and-Place (PnP) kitting
operations, across three compatibility-graph cases:

| Paper name | Internal case ID | Description |
|---|---|---|
| **BTSP-Full** (Full Placing Node Compatibility) | Case 1 | Complete bipartite graph — every GR node compatible with every KH node |
| **BTSP-Single** (Single Placing Node Compatibility) | Case 2 | Perfect one-to-one GR↔KH matching |
| **BTSP-Cluster** (Cluster Placing Node Compatibility) | Case 3 | Cluster-based sparse compatibility, GR nodes grouped by column |

Five solution methods are implemented and benchmarked:

| Method | Method string | Applies to | Paper |
|---|---|---|---|
| **Exact IP** — CBC and CPLEX, with iterative subtour elimination | `exact_cbc`, `exact_cplex` | all cases | Section 5.1 |
| **Nearest Neighbor (NN)** — standard construction heuristic | `nearest` | BTSP-Full | Section 5.2.1 |
| **2-opt** — local search with sub-path reversal | `2-opt` | BTSP-Full | Section 5.2.1 |
| **Adjusted Nearest Neighbor (adjNN)** — NN with cluster pruning and MRV priority | `nearest` (with `experiment_case` 2 or 3) | BTSP-Single, BTSP-Cluster | Section 5.2.2 |
| **Clustered 2-opt (C2-opt)** — in-place exchange of two same-cluster KH nodes | `clustered-2-opt` | BTSP-Cluster | Section 5.2.2 |
| **Q-learning** — tabular RL approach | `q-learning` | BTSP-Full, BTSP-Single | Section 5.2.3 |

`nearest` selects the standard NN for `EXPERIMENT_CASE = 1` and adjNN for
`EXPERIMENT_CASE = 2` or `3`; the two share one method string.

---

## Repository structure

```
.
├── test_env.py                      # Main entry point — runs the full experiment suite
├── run_single_instance.py           # Run a single instance for quick testing/debugging
├── test_main.py                     # Core orchestration: runs all requested methods on one instance
├── exact_method.py                  # Exact IP model + iterative subtour elimination (Section 5.1)
├── heuristic_methods.py             # NN, 2-opt, adjNN and C2-opt (Sections 5.2.1–5.2.2)
├── reinforcement_learning_method.py # Q-learning implementation (Section 5.2.3)
├── graph_creation.py                # Builds the directed bipartite graph from a distance matrix
├── instance_generators.py           # Generates BTSP-Full / -Single / -Cluster instances
├── parse_json.py                    # Instance I/O: JSON and TSPLIB (.tsp) loading
├── convert_to_tsplib.py             # Converts generated JSON instances to TSPLIB format
├── aggregate_results.py             # Aggregates per-run CSVs into summary Excel workbooks
├── exact_lp_relaxation_test.py      # LP relaxation / integrality gap diagnostic (see below)
├── Experiment Results All Cases/  # Pre-generated instances and results shipped with the repo
└── README.md
```

File names are lower-case (`test_env.py`, `test_main.py`); on case-sensitive
filesystems they must be invoked exactly as written above.

---

## Requirements

- **Python 3.12** (as used in the paper; earlier 3.x versions likely work but are untested)
- **CBC solver** — bundled with PuLP, no separate installation needed
- **CPLEX 22.1.2** (optional, academic or commercial license) — required only
  for the `exact_cplex` method; the pipeline runs fully on CBC alone if
  CPLEX is not available

### Python packages

```
pip install pulp pandas numpy networkx matplotlib openpyxl
```

---

## Setup

### 1. CPLEX (optional)

To reproduce the CBC-vs-CPLEX comparison (Section 6), set the `CPLEX_PATH`
constant at the top of `test_main.py` to your local CPLEX binary:

```python
# macOS example
CPLEX_PATH = '/Applications/CPLEX_Studio2212/cplex/bin/arm64_osx/cplex'

# Linux example
CPLEX_PATH = '/opt/ibm/ILOG/CPLEX_Studio2212/cplex/bin/x86-64_linux/cplex'
```

If CPLEX is not available, simply omit `'exact_cplex'` from your methods
list; every other method runs unchanged.

### 2. Verify the install

```bash
python run_single_instance.py
```

This runs a single small BTSP-Full instance (10×10) through the exact and
heuristic methods and prints the cost and execution time for each — a quick
way to confirm your environment before launching the full suite.

---

## Quickstart: running a single instance

Edit the configuration block at the top of `run_single_instance.py`:

```python
INPUT_FILE  = "Experiment Results All Cases/Case1/GR_1x2x5_KH_2x5/Run_1/input_GR_1x2x5_KH_2x5_Run_1.tsp"
OUTPUT_FILE = "output_single_run.json"
EXPERIMENT_CASE = 1   # 1 = BTSP-Full, 2 = BTSP-Single, 3 = BTSP-Cluster
METHODS = ['nearest', '2-opt', 'q-learning', 'exact_cbc', 'exact_cplex']
```

Then run:

```bash
python run_single_instance.py
```

`EXPERIMENT_CASE` determines which construction heuristic is used —
standard NN for BTSP-Full, adjNN for BTSP-Single and BTSP-Cluster. It does
not change the instance file itself, since the compatibility structure is
already encoded in which edges exist in the instance's distance matrix.

For a BTSP-Cluster instance, use:

```python
INPUT_FILE = "Experiment Results All Cases/Case3/GR_1x2x5_KH_2x5/Run_1/input_GR_1x2x5_KH_2x5_Run_1.json"
EXPERIMENT_CASE = 3
METHODS = ['nearest', 'clustered-2-opt', 'exact_cbc']
```

---

## Reproducing the full experiment suite

`test_env.py` is the main entry point used to generate the results behind
Tables 3–6 (Section 6). Edit the `CONFIGURATION` block at the top:

```python
CASES_TO_RUN = [1, 2, 3]
METHODS_PER_CASE = {
    1: ['nearest', '2-opt', 'q-learning', 'exact_cbc', 'exact_cplex'],
    2: ['nearest', 'q-learning', 'exact_cbc', 'exact_cplex'],
    3: ['nearest', 'clustered-2-opt', 'exact_cbc', 'exact_cplex'],
}
N_RUNS = 10
INSTANCE_CONFIGS = [ ... ]   # 18 sizes
BASE_DIR = "Experiment Results All Cases"
```

Then run:

```bash
python test_env.py
```

Note that `2-opt` applies only to Case 1: under compatibility constraints a
sub-path reversal re-pairs GR and KH nodes of different component types, so
no feasible 2-opt move exists (Section 5.2.2). Case 3 uses `clustered-2-opt`
instead; Case 2 uses adjNN alone.

**Note on scale:** the full 18-size × 3-case × 10-run suite is
computationally heavy at the largest sizes (the 300×300 BTSP-Single
instance alone takes on the order of 20+ minutes per run with CBC — see
Table 5 in the paper). Consider trimming `INSTANCE_CONFIGS` and `N_RUNS`
for a quick smoke test before committing to a full overnight run.

For the **unequal-set instances** (Table 4, BTSP-Full only, |A| > |B|),
call `instance_generators.generate_case1()` directly with asymmetric GR
and KH position lists — the default configuration of `test_env.py` only
covers equal-set instances.

### Output structure

```
Experiment Results All Cases/
├── Case1/
│   └── GR_1x2x5_KH_2x5/
│       └── Run_1/
│           ├── input_GR_1x2x5_KH_2x5_Run_1.json
│           ├── output_GR_1x2x5_KH_2x5_Run_1.json
│           └── results_GR_1x2x5_KH_2x5_Run_1.csv
├── Case2/
└── Case3/
```

---

## Aggregating results

Once the experiment suite has completed, aggregate all per-run CSVs into
summary Excel workbooks (one per case):

```bash
python aggregate_results.py
```

This produces `Experiment Results Case1.xlsx`, `Case2.xlsx`, `Case3.xlsx`,
each with five sheets: raw data, per-instance mean/std summary, a
cost/gap/time pivot table, a paper-table-formatted view, and a CBC-vs-CPLEX
solver comparison with speedup ratios.

The base directory constant in `aggregate_results.py` must match `BASE_DIR`
in `test_env.py` (both default to `"Experiment Results All Cases"`).

---

## TSPLIB format conversion

For reproducibility using standard TSP tooling, generated JSON instances
can be converted to TSPLIB format (`FULL_MATRIX` explicit-weight format):

```bash
python convert_to_tsplib.py
```

This recursively finds all `input_*.json` files under the base directory and
writes a matching `.tsp` file alongside each one, without modifying the
original JSON. Incompatible GR→KH pairs are encoded with a large penalty
weight, preserving the compatibility-induced sparsity. `.tsp` files can be
loaded directly by `run_single_instance.py` and `test_env.py` via
`parse_json.load_instance()`, which auto-detects the format from the file
extension.

---

## LP relaxation / integrality gap diagnostic

`exact_lp_relaxation_test.py` is a standalone diagnostic that solves the
**root LP relaxation** of the exact IP model (Section 5.1, without the
subtour-elimination constraints) using CPLEX, and compares it against the
proven IP optimum to report the integrality gap. It supports the discussion
of formulation tightness in the response to reviewers and is not required to
reproduce the paper's main tables.

```bash
python exact_lp_relaxation_test.py
```

Requires CPLEX. Edit `INSTANCE_CONFIGS` (single-run mode) or
`AVERAGED_INSTANCE_CONFIGS` together with `USE_AVERAGING = True` (10-run
averaged mode, using `build_run_paths()`) at the bottom of the file to
select which instances to check.

---

## Instance file format

Instances are stored as JSON with the following structure:

```json
{
  "route": "robot-pick-seq-opt",
  "uuid": "...",
  "generated_at": 0,
  "data": {
    "method": "all",
    "start_node": "0.0",
    "end_node": "0.0.0",
    "distanceMatrix": [
      {"edge": "(1.1.1, 1.1)", "distance": 14532}
    ]
  }
}
```

Node naming convention:

- `0.0` — depot (fixed start node)
- `0.0.0` — return node (fixed end node)
- `row.col.component` (3-part) — GR (gravity rack / picking) nodes
- `holder.block` (2-part) — KH (kit holder / placing) nodes

An edge is present in `distanceMatrix` only if it is feasible. For
BTSP-Single and BTSP-Cluster the incompatible GR→KH edges are therefore
simply absent, while every KH→GR edge is present. Case 3 instances also
carry a `component_types` block recording the cluster of each GR and KH
node.

---

## License

This repository is licensed under a Creative Commons
Attribution-NonCommercial-NoDerivs 3.0 Unported License. See the license
header in each source file, or
<http://creativecommons.org/licenses/by-nc-nd/3.0/>.

## Citation

If you use this code, please cite:

> Giannakos, K., Tsakoumis, D., Koronakos, G., Plitsos, S., Eirinakis, P.,
> Vivo, G., & Nicotera, A. (2026). Optimising robotic pick-and-place
> operations and the application of RMS principles. *International Journal
> of Production Research*, 1–26.
> <https://doi.org/10.1080/00207543.2026.2738919>

```bibtex
@article{giannakos2026optimising,
  author  = {Giannakos, K. and Tsakoumis, D. and Koronakos, G. and Plitsos, S. and Eirinakis, P. and Vivo, G. and Nicotera, A.},
  title   = {Optimising robotic pick-and-place operations and the application of {RMS} principles},
  journal = {International Journal of Production Research},
  year    = {2026},
  pages   = {1--26},
  doi     = {10.1080/00207543.2026.2738919}
}
```
