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
