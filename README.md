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
| Figure 2: relative-gap distribution, 1,000 instances (Section 5.1) | `python run_tests.py` | Gurobi, Mosek | `results/rel_gap_distribution.png` |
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
solver and no floating point. It:

1. enumerates all 3^4 = 81 KKT active-set patterns of the box QP over the
   rationals and confirms that the optimal value is 0, attained at x = 0
   (the four patterns with singular reduced Hessians have inconsistent
   stationarity systems);
2. verifies that the point of Proposition 12 is feasible for the relaxation,
   by checking that the five leading principal minors of its moment matrix are
   strictly positive (1, 87/1024, 1659/1048576, 4221/536870912,
   915/549755813888) and that it satisfies all upper and lower RLT bounds;
3. evaluates its objective exactly as -109/1024, so the relaxation gap is at
   least 109/1024 > 0.

Without `--exact`, the script also uses Mosek to reproduce the optimal value
-0.1220566 of the relaxation, its rank-3 solution and active-set pattern,
Table 6, and the exact rational certificate (objective -14113/100000000)
against the relaxation strengthened by full RLT and the triangle inequalities.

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

```text
src/
  define_constants.py          numerical tolerances
  analysis_functions.py        instance generation, QP and SDP solves, structural analysis
scripts/
  tightness_figure.py          Figure 1
  run_tests.py                 Figure 2
  run_structure_search.py      Section 5.1 fixed-dimension search
  run_pricing.py               Tables 2 and 3
  run_allocation.py            Table 4
  run_laplacian.py             Figure 3 and Table 5
  verify_counterexample.py     Example 4, Proposition 12, Table 6
  counterexample_numerics.py   the Mosek part of verify_counterexample.py
  gap_figure2.py               Figure 4
  run_sparsity.py              sparsity remark in the Conclusions
results/
  tightness_projection.pdf, .png   Figure 1
  rel_gap_distribution.png         Figure 2
  bounds1.csv, .pdf, .png          Figure 3
  table5.csv, table5_raw.csv       Table 5 (summary and every instance)
  gap_projection2.pdf, .png        Figure 4
```

The files in `results/` are the ones that appear in the paper.

## The relative gap

Several scripts report the relative gap

```text
rel_gap = (p - d) / max(1, |p + d| / 2)
```

where `p` is the optimal value of the QP and `d` is the dual objective value
of the SDP relaxation. The dual value is used because weak duality makes it a
rigorous lower bound, so the relative gap is nonnegative and is zero exactly
when the relaxation is tight. Instances with a relative gap above 1e-4 are
flagged as possible counterexamples.

## License

MIT. See [LICENSE](LICENSE).
