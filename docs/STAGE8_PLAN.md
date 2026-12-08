# Stage 8 — Stronger experimental baselines

Started 2026-12-08 from the merged Stage 7 foundation.

## Proposed experimental protocol

- Compare matched FedAvg and DP-FedAvg using identical dataset selections, partitions, initial parameters, optimizer, learning rate, batch size and local epochs. The DP sampling and clipping mechanisms necessarily differ.
- Proposed Dirichlet alpha grid: 0.1, 0.5, 1.0, 10.0; seeds 42, 43, 44.
- Proposed fixed accountant targets: epsilon 2, 4, 8, at delta 1e-5; clipping C=1.0 initially. These are research comparison points, not recommended deployment budgets.
- Pilot subset runs first; only then launch 15-round full-data runs. This is a proposed grid, not completed evidence.
- Report per-seed outcomes, paired accuracy differences and sample standard deviations. Do not treat seeds as proof of statistical significance.
- Record partition identity and observed heterogeneity; distinguish label and quantity skew. Controlled equal-size partitioning is a separate pending experiment design task.

## First implementation

- Shared noise calibration uses the maximum estimated client epsilon over fixed, full-participation schedules.
- Opacus Poisson sampling rate is 1 / ceil(n / batch size), with steps equal to loader length times rounds times local epochs.
- Bisection searches for a shared sigma whose estimate does not exceed the target, using the same finite RDP order grid as server accounting.
- CLI --target-epsilon is mutually exclusive with --sigma, requires --enable-dp, and cannot be used with --secure-rng.
- Actual reported client sample rates, step counts and noise must match the plan; final accountant estimate must match the plan and respect the target.
- Calibration is conditioned on client sizes, not a formal transcript-wide privacy guarantee. Data-dependent calibration and the metadata assumptions require separate review.
- Five calibration regression tests added. Local suite and smoke runs pending.

## Acceptance gates

1. Full regression suite passes.
2. Target calibration passes on subset runs with multiple alpha values.
3. Matched baseline identity and experimental configuration are validated.
4. Heterogeneity diagnostics and controlled comparisons are implemented.
5. Pilot results validate before full-scale execution.
6. Full-scale evidence and statistical reporting are completed or explicitly marked pending if compute limits prevent them.

No historical artifacts are overwritten. New Stage 8 pilots use explicit results/stage8 paths.

## Implementation and acceptance update — 2026-12-08

User reports successful local regression and smoke testing through controlled partition implementation (130 expected tests). Exact numerical pilot results were not supplied. The automated runner and six additional regression tests were added subsequently and require execution before final engineering acceptance.

- Research-only index fingerprints and partition diagnostics identify matching selections and assignments, not dataset contents. Label total variation and client-size coefficient of variation measure distinct aspects of heterogeneity.
- Balanced Dirichlet constrains client capacities to differ by at most one; its sequential capped allocation is not an unconstrained Dirichlet draw. Quantity-skew partitioning approximately preserves label proportions with nominal capacity ratios; discrete counts limit exact matching.
- Pilot profile: three settings (original Dirichlet alpha 0.1, balanced Dirichlet alpha 0.1, quantity ratio 5), seeds 42 and 43, two rounds, epsilon target 4; 6 controls and 6 private runs.
- Full profile: both Dirichlet modes at alpha 0.1, 0.5, 1 and 10; quantity ratios 1 and 5; seeds 42–44; 15 rounds; targets 2, 4 and 8. 30 controls and 90 private runs, 1800 federation rounds. This expanded matrix is a proposed design, not measured evidence.
- Runner validates each completed configuration and matched pair, uses isolated directories, and writes plan.json, pairs_partial.json, pairs.json, aggregate.json, aggregate.csv and completion.json. Completion marker is written only after all runs and aggregates succeed. No resume support: retain failed directories for diagnosis and use a new output path.
- Aggregation reports per-seed paired gaps and sample standard deviations, not confidence intervals or significance claims.

### Final engineering acceptance commands

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/run_stage8.py --profile pilot --execute --output-dir results/stage8/final_pilot
```

Expected suite: 136 tests with the historical-artifact skip. Expected pilot: 12 runs, 6 matched pairs, 3 complete groups. Inspect completion.json and aggregate.csv. Full-profile execution is intentionally separate and requires compute planning. Preview with python scripts/run_stage8.py --profile full (no training without --execute). No full-data result or formal transcript privacy claim is made. The privacy limitations inherited from Stage 7 remain active.

## Pilot acceptance — 2026-12-08

The user supplied the final pilot completion record: status Success, profile pilot, 12 training runs, 6 validated matched pairs, and 3 complete statistical groups. The local working tree was clean, synchronized with origin/research-stage8, and git diff --check origin/main...HEAD produced no warnings. Earlier local testing was reported successful; the final 136-test regression summary was not separately supplied. Numerical aggregate results have not been independently inspected. The engineering milestone is accepted for merge based on the reported testing and successful pilot. Full-data benchmarking (120 runs) and scientific conclusions remain outstanding. No transcript-wide privacy guarantee is claimed.
