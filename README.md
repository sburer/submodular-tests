# Submodular Box QP and SDP Relaxation

Code accompanying the paper *On the Semidefinite Representability of
Continuous Quadratic Submodular Minimization With Applications to Pricing and
Moment Problems* (Operations Research, manuscript OPRE-2026-03-2805).

The paper studies quadratic submodular minimization over the box [0,1]^n
(QSMB) and a polynomially sized SDP relaxation of it. It proves that the
relaxation is tight for n <= 3 and exhibits an explicit n = 4 instance on which
it is not. This repository reproduces every computational result in the paper:
the numerical experiments of Section 5 and the verification of the
counterexample in Section 6.4.

Table, figure, section, and proposition numbers below refer to the
Operations Research version of the manuscript.

## What reproduces what

Run every command from the `scripts/` directory.

| Paper result | Command | Solvers | Output |
| --- | --- | --- | --- |
| Figure 1: nested relaxations for n = 3 (Section 2) | `python tightness_figure.py --outbase ../results/tightness_projection` | Mosek | `results/tightness_projection.pdf`, `.png` |
| Figure 2: relative-gap distribution, 1,000 instances (Section 5.1) | `python run_tests.py` | Gurobi, Mosek | `results/rel_gap_distribution.pdf`, `.png` |
| Section 5.1: 34,000 fixed-dimension instances, rank and active-set structure | `python run_structure_search.py` | Gurobi, Mosek | printed summary |
| Tables 2 and 3: three-product pricing (Section 5.2) | `python run_pricing.py` | Mosek; Gurobi for the independent check | printed tables |
| Table 4: stratified sampling allocation (Section 5.3) | `python run_allocation.py` | Mosek | printed table |
| Figure 3: subquantile bounds, grounded path (Section 5.4) | `python run_laplacian.py` | Mosek | `results/bounds1.csv`, `.pdf`, `.png` |
| Table 5: Laplacian energy percentage gap (Section 5.4) | `python run_laplacian.py --energy` | Mosek | `results/table5.csv`, `results/table5_raw.csv` |
| Example 4, Proposition 12, Table 6: the n = 4 counterexample (Section 6.4) | `python verify_counterexample.py` | Mosek | printed verification |
| Example 4 and Proposition 12, exact part only | `python verify_counterexample.py --exact` | none | printed verification |
| Figure 4: the counterexample projected (Section 6.4) | `python gap_figure2.py --outbase ../results/gap_projection2` | cvxpy with Clarabel | `results/gap_projection2.pdf`, `.png` |
| Conclusions: sparsity remark (Section 6) | `python run_sparsity.py` | Gurobi, Mosek | printed summary |

`run_allocation.py --table` skips the enumeration over all 406 allocations and
reports Table 4 at the two optimal allocations only.

## The counterexample in exact arithmetic

`verify_counterexample.py --exact` checks the paper's central new claim, that
the relaxation is not tight for n >= 4, in exact rational arithmetic, with no
solver and no floating point: the optimal value of the box QP (by enumerating
all 81 KKT active-set patterns), the feasibility of the point in
Proposition 12, and the resulting gap. Without `--exact`, the script also uses
Mosek to reproduce the numerical results of Section 6.4, including Table 6.

## Reproducibility

Every randomized experiment is seeded, so all results are deterministic:

| Script | Seeds |
| --- | --- |
| `run_tests.py` | seeds 1 to 1,000, one instance per seed |
| `run_structure_search.py` | seeds 1 to N at each n: N = 20,000, 8,000, 4,000, 2,000 for n = 4, 5, 6, 7 |
| `run_sparsity.py` | seeds 1 to 400 per configuration |
| `run_laplacian.py --energy` | `numpy.random.default_rng([seed, n, graph])`, default `--seed 1`, 1,000 instances per cell |

`tightness_figure.py`, `gap_figure2.py`, `run_pricing.py`,
`run_allocation.py`, and `verify_counterexample.py` use no randomness.

## Requirements

Tested with:

| Software | Version | Used by |
| --- | --- | --- |
| Python | 3.12.2 | everything |
| NumPy | 2.1.3 | everything |
| SciPy | 1.17.1 | several scripts |
| Matplotlib | 3.10.9 | the figure scripts |
| [Mosek](https://www.mosek.com/) | 11.0.19 | all SDPs except Figure 4 |
| [Gurobi](https://www.gurobi.com/) | 13.0.2 | global solution of the nonconvex box QPs |
| [cvxpy](https://www.cvxpy.org/) with Clarabel | any recent | `gap_figure2.py` only |

Mosek and Gurobi are commercial solvers. Both offer free academic licenses.
`verify_counterexample.py --exact` needs only Python and NumPy.

## Repository layout

- `scripts/`: one script per result, as listed above. `counterexample_numerics.py`
  holds the Mosek part of `verify_counterexample.py` and is not run directly.
- `src/`: shared code (instance generation, QP and SDP solves, structural
  analysis) and numerical tolerances. Scripts that use it add it to the
  Python path themselves, so the repository needs no installation step.
- `results/`: the figures as they appear in the paper, plus the data behind
  Figure 3 (`bounds1.csv`) and Table 5 (`table5.csv`, and `table5_raw.csv`
  with every instance).

## License

MIT. See [LICENSE](LICENSE).
