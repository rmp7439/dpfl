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
