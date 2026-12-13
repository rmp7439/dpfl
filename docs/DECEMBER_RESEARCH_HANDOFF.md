# December research handoff — 2026-12-13

## Scope and status

Stage 7 and Stage 8 engineering were merged previously. This branch adds a separate research simulator and analysis utilities, without altering existing Flower entrypoints, model, tests, or historical artifacts. New code has NOT been executed or tested at the user's request. Compatibility is a design objective, not a verified result. Do not merge until the user elects to verify it.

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

Outstanding: tests, all new experiments, full Stage 8 experiments, literature, formal privacy model, secure randomness compatibility, private resume, causal ablations and manuscript conclusions. The original exact Stage 13 scope was not established; this handoff is a proposed consolidation scope.
