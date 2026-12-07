# Stage 7 development review — 2026-12-07

Scope: initial correctness hardening and modularization, not completion of Stage 7 or a new research contribution. Original main commit: 12f5b90. Reviewed development commit: 0dd6a0a (34 commits ahead, 20 changed files before this report).

## Implemented
- Reject incomplete, duplicate or invalid privacy accounting records.
- Read actual DP step counts from Opacus RDP history; reject unsupported within-round schedules.
- Remove shared checkpoint statistics writes; reject private weight-only resume.
- Suppress raw private training loss and accuracy; retain non-private reporting.
- Add opt-in secure RNG with explicit dependency failure; deterministic research mode remains the default.
- Match default SGD momentum at 0.0; historical private runs used 0.9.
- Validate partition coverage and reject empty clients; process actual unique class labels.
- Reduce duplicate console logs and narrowly filter known warnings.
- Extract privacy, optimizers, reproducibility, client, strategy, evaluation and checkpoint modules.
- Document intended privacy assumptions in PRIVACY_MODEL.md.

## Verification evidence
User-reported Windows CPU environment: Python 3.13.14, PyTorch 2.13.0+cpu, Opacus 1.6.0, Flower 1.36.0, Ray 2.58.0.
Initial suite: 73 tests, 72 passed, one skipped. Last explicitly confirmed suite before final strategy/evaluation/checkpoint extractions: 99 tests, 98 passed, one skipped. Latest expected count: 101; fresh output not yet supplied. The existing reproducibility tests compare stored artifacts, not fresh training, so passing them does not demonstrate reproducibility of the revised code.

Fresh smoke results supplied by user (before final modularization):
| Run | Rounds | Final test accuracy | Accountant epsilon |
| --- | ---: | ---: | ---: |
| smoke_dp_seed42 | 2 | 13.5% | 4.4430 |
| smoke_fedavg_seed42 | 2 | 16.5% | n/a |
| logging_check | 1 | 13.5% | 3.6054 |

All three clients completed each round. DP steps per round: 15, 9, 9. These are functional checks on 1000 training samples, not performance benchmarks. Raw outputs and full artifacts have not been independently archived here. The secure RNG CLI correctly rejected missing torchcsprng; actual secure training remains unverified.

## Remaining issue register
| Priority | Issue | Acceptance gate |
| --- | --- | --- |
| P0 | Public deterministic noise and secure dependency | Validate secure execution in an isolated compatible environment; no end-to-end guarantee until all privacy assumptions hold |
| P0 | Size-dependent sampling, weighting and partition adjacency | Specify a defensible neighboring-dataset mechanism and public metadata assumptions |
| P0 | Private resume | Restore and validate cumulative accounting, round offsets, configuration and model state; keep disabled meanwhile |
| P1 | Same-directory overwrite and shared profiling | Isolate all new artifacts and reject collisions; preserve historical data |
| P1 | Diagnostic probe changes RNG state and races on validation.json | Remove or isolate probe using synthetic inputs; verify fresh-run reproducibility |
| P1 | Fresh reproducibility | Compare two new same-seed runs and a different-seed run, including checkpoint arrays, hashes, epsilon and step counts |
| P1 | Evaluation leakage into model selection | Separate independent validation and held-out test sets |
| P1 | Matched sampling protocol | Add comparable Poisson non-private and clipping-only controls |
| P1 | Artifact consumers and historical claims | Audit plotting/validation scripts for absent private loss and new metadata; rerun matched experiments |
| P2 | Deprecated Flower API | Migrate and validate against the current simulation results |
| P2 | Controlled heterogeneity | Separate label and quantity skew |
| P2 | Target epsilon calibration and FedProx | Implement as baselines after correctness gates |

## Next acceptance check
Run the full current test suite and fresh two-round private/non-private smoke experiments in distinct unused output directories. Then repeat the private experiment with the same seed in another unused directory, and compare summaries and checkpoint weights. Do not interpret matching accuracy alone as exact reproducibility. Do not overwrite historical artifacts or merge to main yet.

## Fresh Stage 7 reproducibility evidence (2026-12-07, 08:41–08:44 IST)
User supplied complete summary.json contents from three fresh two-round private subset runs after the module extractions, with SGD momentum 0.0, 3 clients, 1000 training samples, 200 test samples, batch size 32, sigma=1, C=1, alpha=0.1 and deterministic research RNG.

| Run | Seed | Accuracy trajectory (%) | Epsilon estimate | Runtime (s) |
| --- | ---: | --- | ---: | ---: |
| repro_A | 42 | 13.5, 13.5 | 4.442962601652252 | 19.2708 |
| repro_B | 42 | 13.5, 13.5 | 4.442962601652252 | 18.0190 |
| repro_C | 43 | 6.5, 7.0 | 4.696513893070338 | 18.3686 |

A and B initial hash: 00c43041ea88aeae6062c53a51a03a08e6ced7c38624c6cab9f84770086177f3

A and B final hash: 98a07732ea2c5feba2ffb8d38b12bb4fc4f717b4e4bddd4d2638505484cdefcb

C initial hash: 3f269f49a0401293b0f9c9032383bb2c7de05abc1d8bc05e725d9431efab2fec

C final hash: 5e5860eabc1e9d4cc1b7faf5d0a848344c58f01b9765264fd4052b368f454b6a

A/B per-client cumulative steps: 30,18,18; C: 30,20,16. All clients participated in every round without failures. Same-seed client details and accuracy histories match, and all three summaries suppress raw training metrics. Summary-level reproducibility check passes. Direct checkpoint array comparison, fresh non-private smoke validation after final extraction, and explicit confirmation of the 101-test suite remain outstanding. These results do not establish secure randomness, full-scale reproducibility or transcript-wide DP. Different seeds also change the subset and partition, so this is not an isolated optimizer-seed ablation.

Note: total_dp_steps in the current summary represents the maximum cumulative client steps (30), not the sum across clients (66 in each of these three runs). The separate client_details records are authoritative for interpreting individual step counts. Rename or clarify the aggregate field in a future schema revision.

## Final Stage 7 cleanup (implementation complete; verification pending)
- New federated runs reserve a unique default directory under results/stage7/runs or require a new/empty explicit directory. A reservation marker prevents reuse, including failed runs. Existing artifacts are not deleted. New sweeps use unique directories; historical aggregation/figure readers still point to historical data unless adapted separately.
- Profiling writes are run-local and disabled on the secure-mode server path. Timing metadata still requires privacy review.
- Removed the diagnostic forward/backward pass on actual private training data. Synthetic gradient checks remain in tests. Model hashes can change from earlier Stage 7 runs because the probe previously consumed randomness.
- Preserved legacy total_dp_steps as the maximum per-client count; added max_client_dp_steps and sum_client_dp_steps.
- Aggregation test checkpoints now use a temporary directory. Existing local folders are not deleted remotely. Stage 7 outputs are ignored by Git by default; archive selected evidence deliberately.
- Added five artifact isolation tests (expected suite: 106 tests, 105 pass and one historical-artifact skip). Added scripts/verify_stage7.py for direct checkpoint-array and summary verification.

Closure requires the current full suite, a new same-seed pair and different-seed private smoke run checked by the verifier, and a fresh non-private smoke run. The earlier reproducibility evidence predates diagnostic removal and does not substitute for this check. Secure RNG compatibility, formal transcript privacy, safe private resume, full-scale replication and experimental redesign remain explicit later-stage gates. Do not merge main until review. No novelty claim.

## Stage 7 acceptance — 2026-12-07
User reported 106 tests executed in 14.383 seconds, OK (skipped=1), and a clean working tree synchronized with research-v2. Final private runs passed scripts/verify_stage7.py: same-seed summaries and every round's checkpoint arrays match; different-seed initial and final hashes diverge; final checkpoint hashes and DP step metadata validate for all runs. Final non-private smoke run completed with 16.50% accuracy. The pre-merge diff check identified whitespace-only issues in eight files, which were subsequently cleaned. The final engineering acceptance scope is satisfied by the reported tests and smoke results; secure execution, formal transcript privacy, safe private resume and full-scale benchmarking remain outstanding research gates.
