# Stage 7: Privacy model and scope

Status: proposed research threat model, not a verified end-to-end privacy guarantee.
Date: 2026-12-07.

## Protected unit and adjacency

The intended protected unit is one training example, not an entire client or a person with multiple examples. Use add/remove-one-record adjacency within one client's dataset, with all other clients' records and assignments unchanged. Client-level privacy is not claimed.

The benchmark's label-dependent Dirichlet partitioner is not itself a private mechanism. Disjointness of one realized split is insufficient to prove that rerunning partitioning on neighboring datasets preserves adjacency. Treat the partition as an experimental setup; a real deployment must justify fixed assignments, neighboring-dataset behavior, and the sampling/size assumptions separately.

## Adversary and release boundary

Target an honest-but-curious server observing client updates and the public protocol transcript. Clients execute the prescribed algorithm; their raw records, internal gradients and secret randomness remain inaccessible. This is a trusted local training assumption, not client-level local DP or secure aggregation. Malicious clients, poisoning, compromised devices, collusion with a compromised target client, and timing or hardware side channels are outside the current formal model.

Only independent public evaluation data may be used for unprotected evaluation metrics. Client sizes, participation, sampling probabilities, number of steps, aggregation weights and other released metadata must be fixed independently of protected records, public under a justified adjacency model, or separately protected. Merely declaring an exact private record count public does not make it compatible with unrestricted add/remove adjacency. The current data-size-dependent loader and weighting scheme need a formal resolution before a transcript-wide claim.

## Conditional accounting argument

For a fixed client k and round t, let q[k,t] be the Poisson sampling probability, sigma[k,t] the Gaussian noise multiplier, and S[k,t] the actual accountant-recorded DP steps. At Renyi order a > 1, sum S[k,t] times the sampled Gaussian mechanism RDP cost over rounds. This assumes the per-step mechanism and sampling satisfy the accountant's conditions, including suitable hidden independent randomness. Convert the accumulated RDP curve to (epsilon[k], delta) using Opacus's conversion at delta = 1e-5.

For fixed disjoint assignments and valid conditional per-client mechanisms under the same adjacency model, the interactive transcript can be bounded by the maximum client epsilon at the common delta: other clients' operations on unchanged data and prior private outputs do not add direct privacy cost for the changed record. Aggregation and public evaluation are post-processing only if they use private releases and public/independent inputs. The max is not a proof when partitioning, metadata or schedules depend on raw protected data outside the mechanism.

The code currently supports constant sampling and noise within a round, all-client participation, and fresh runs only for DP. Adaptive schedules require an appropriate conditional composition argument or privacy filter; do not assume retrospective accounting alone gives a fixed budget guarantee.

## Execution modes

- Default research mode: deterministic public seeds; epsilon is an accountant-based experimental estimate, not a defensible privacy guarantee for the released transcript.
- Opt-in --secure-rng: requires Opacus secure_mode and torchcsprng, with no insecure fallback. Actual secure training has not been validated in the current Windows/Python 3.13 environment. Secure randomness alone does not establish privacy.

## Stage 7 limitations and acceptance gates

- Raw training loss and accuracy were removed from the DP training release path; historical artifacts remain unchanged.
- Resolve exact size-dependent sampling, aggregation weights, and partition adjacency before claiming transcript privacy.
- Audit timing, diagnostic probes, logging, error paths and metadata; no side-channel protection is claimed.
- Private resume is disabled until cumulative accounting and round state can be restored safely.
- Verify secure training in a compatible isolated environment.
- Run fresh end-to-end private and non-private experiments into separate output directories; legacy accuracy results used different momentum.
- Reconcile plotting/validation consumers with suppressed private training loss.
- Independently review the mathematical assumptions and accounting implementation.

Until these gates are addressed, describe the repository as an experimental DP-SGD federated learning framework reporting accountant estimates, not a certified or production-ready privacy system.
