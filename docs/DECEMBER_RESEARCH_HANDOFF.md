# December research handoff — 2026-12-13

## Scope and status

Stage 7 and Stage 8 engineering were merged previously. This branch adds a separate research simulator and analysis utilities, without altering existing Flower entrypoints, model, tests, or historical artifacts. The user subsequently reported successful tests and supplied a completed 24-run pilot and aggregate results on December 13, 2026. The initial pilot failed because Opacus received an evaluation-mode model; commit 7c71a2f corrected this, and pilot_02 succeeded. Compatibility is verified only to the extent of the reported regression tests and supplied pilot evidence.

## Stage 9: diagnostic implementation

The public CIFAR-10 simulator records per-round weighted RMS client drift relative to the weighted aggregate update, individual update norms and alignment, test accuracy, and optional per-example gradient clipping counts and norm summaries. These are descriptive diagnostics; clipping excess is not the actual aggregate gradient distortion vector. Clipping statistics require explicit public-data authorization and are not a private release. Noise and clipping effects are not causally separated by the present four-method comparison.

## Stage 10: literature review (outstanding)

Review FedProx, heterogeneous DP-FL, per-client noise calibration and personalized privacy, RDP accounting, and public-data diagnostic methods. Establish priority and identify a gap before claiming novelty. No literature review or novelty conclusion is implied by implementing a candidate. A literature-dependent proposed method remains subject to revision.

## Stage 11: candidate implementation

Compare shared noise calibrated to the maximum client accountant estimate with individual static noise calibration to the same per-client target. Full participation, fixed client schedules, record-level conditional accounting only. Different client noise values do not by themselves establish a new algorithm. Calibration depends on data-derived client sizes. Deterministic randomness and raw diagnostics preclude a transcript-wide DP claim. FedProx is provided as a non-private reference only; DP-FedProx is not implemented. The separate CPU sequential simulator uses matched partition, initialization and SGD settings internally; its outputs are not interchangeable with prior Flower experiments.

## Stage 12: evaluation code

Preview pilot or full plans:

    python scripts/run_dec_research.py --profile pilot
    python scripts/run_dec_research.py --profile full

When verification is authorized, execute a pilot in a new directory:

    python scripts/run_dec_research.py --profile pilot --execute --output-dir results/dec_research/pilot_01

Generate an evidence report only after the completion marker exists:

    python scripts/report_dec_research.py results/dec_research/pilot_01 --output results/dec_research/pilot_01/report.md

Pilot: 24 runs / 48 rounds. Full: 120 runs / 1800 rounds. Full plan is separate from Stage 8's outstanding 120-run matrix. No full experiment should run without compute planning. Failed runs remain intact; automatic resume is not provided.

Analyze a completed Stage 8 research summary without retraining:

    python scripts/research_diagnostics.py results/stage8/final_pilot/pair_000_eps_4/summary.json

The output is counterfactual accounting, not a measured candidate accuracy.

## Stage 13: consolidation

All new outputs should be written to fresh directories. Preserve Stage 7/8 evidence and main. Before release: review new code, execute the existing regression suite, verify a tiny simulator run for each method, verify matching and accounting, evaluate empty Poisson batches and clipping diagnostics, inspect numerical evidence, then review the branch diff and merge only after acceptance.

Outstanding: full December and Stage 8 experiments, literature, formal privacy model, secure randomness compatibility, private resume, causal ablations and manuscript conclusions. Dedicated regression coverage of the new simulator and empty Poisson batches has not been established. The original exact Stage 13 scope was not established; this handoff is a proposed consolidation scope.

## December pilot acceptance — 2026-12-13

User supplied completion.json: Success, 24 runs, 6 comparisons, 3 groups. Report generation completed without errors; git diff --check origin/main...HEAD was clean. Regression testing was reported successful, but the exact test count and detailed test log were not supplied in this acceptance message. Generated results remain local and ignored by Git. The initial failed pilot is retained.

| Partition | FedAvg (%) | FedProx (%) | Shared noise (%) | Client calibrated (%) | Candidate gain (pp) | Shared drift | Candidate drift | Shared mean epsilon | Candidate mean epsilon |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dirichlet alpha 0.1 | 16.50 | 16.75 | 10.00 | 10.00 | 0.00 | 0.383455 | 0.356686 | 3.996466 | 3.996509 |
| Balanced Dirichlet alpha 0.1 | 16.25 | 16.25 | 10.25 | 10.25 | 0.00 | 0.359527 | 0.359527 | 3.992179 | 3.992179 |
| Quantity skew ratio 5 | 14.75 | 15.25 | 10.25 | 10.50 | 0.25 | 0.437943 | 0.324371 | 3.998522 | 3.998522 |

Each group uses two seeds and two rounds on the CIFAR-10 subset. Quantity-skew mean drift is about 25.9% lower, but this observed update agreement includes noise effects and does not establish a causal convergence improvement. Paired accuracy gain sample SD is 0, 0 and 0.353553 pp respectively. Private test accuracies remain near random-guess levels. These are pilot observations, not significance or novelty claims. Engineering acceptance is limited to the implemented research infrastructure; full scientific evaluation remains pending.
