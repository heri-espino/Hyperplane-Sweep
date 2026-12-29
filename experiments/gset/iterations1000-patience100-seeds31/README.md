# G-Set: 1,000 iterations, patience 100, 31 seeds

Experiment005 — protocol v8, one shared ten-graph trial on the ten validated VMs (G1–G10). This is the owner-approved follow-up to the completed seed-0 integration experiment004 at the parent directory, not ten independent experiments. Preserve all earlier results. The full 71-graph cohort has not been dispatched.

## Frozen protocol

- 31 paired rounding seeds 0–30; master PCG64 seed 2026.
- One freshly solved shared CUDA EVA factor per graph, at the prescribed rank; EVA convergence/tolerances unchanged.
- GW, KMeansNM, HS, CHS, PHS32 and PHS96; maximum 1,000 native iterations; stop after 100 consecutive non-improving iterations or earlier fixed-point convergence where implemented (KMeansNM). Existing incumbent-improvement tolerance unchanged. Wall time is telemetry only. Native PHS32/PHS96 iterations are whole candidate batches, not equal direction counts.
- CPU workers 32, BLAS threads 1, no CPU EVA fallback or package changes.
- SNAP/DIMACS10 and BiqMac settings are unchanged and not executed.
- 10 graphs × 31 seeds × 6 methods = 1,860 trajectories, excluding independent replay; one EVA solve plus independent replay per graph.
- The immutable numerical source is pinned by the workflow and recorded per graph. Hardware/software locks are retained per graph. The validated machines have different resolved package versions, so this is a paired per-graph trial, not a homogeneous-environment cross-machine equivalence claim. The stricter shared production campaign gate remains unchanged.

| VM | Graph |
|---|---|
| PCAG103A-02 | G1 |
| PCAG103A-03 | G2 |
| PCAG103A-08 | G3 |
| PCAG103A-15 | G4 |
| PCAG103A-18 | G5 |
| PCAG103A-19 | G6 |
| PCAG103A-20 | G7 |
| PCAG103A-21 | G8 |
| PCAG103A-22 | G9 |
| PCAG103A-23 | G10 |

Each complete graph is published atomically under this directory as G1/, G2/, etc., with raw traces, receipts, hardware/environment, artifact hashes and independently verified cuts. _provenance/Gi.json records the host-specific runtime identity. The job fetches the result, re-solves EVA and replays all 186 trajectories; completion for the trial requires successful publication and replay. Do not overwrite previous bundles.

## Reproduction

Workflow .github/workflows/gset-31-seeds-patience100.yml on the active experimental branch, pinned to the original workflow run commit. It performs CPU regression before ten physical jobs and uses the existing user-level Conda environments. Graphs already exist in the checkout. The workflow checks the dry-run plan's v8 ID, seeds, exact patience, iteration ceiling and trajectory count before computation. No new downloads, installation resolution or BiqMac execution. Retain failures and checkpoint evidence.

Findings: pending execution; report verified graph coverage, seed coverage, stop reasons and iteration distributions before inference. Do not mix v7 seed-0 runs with v8 results.

## G-Set budget extension to 10,000 iterations

Owner authorized continuing all 71 existing experiment007 G-Set graphs on their original ten VMs. The immutable 1,000-iteration baseline is commit 8675864c9657b2a182c5edbebaac47c42599942c, containing all 71 published graph directories. Exact numerical source remains 76d1bc5cfe22516ae908bb05231e662597e486ab (protocol v10; 108 tests passed on original run). Use .github/workflows/extend-gset-10000.yml on main. The workflow checks the common reference runtime, seeds 0–30, original graph identity and baseline settings, then calls the existing continuation command for each graph with cumulative max_iterations=10000, patience=100 and GW patience disabled. The 31 GW trajectories per graph receive another 9,000 iterations each (19,809,000 additional GW hyperplanes across the benchmark); other methods resume only if their original stopping condition is superseded. No legacy reconstruction, fresh EVA or prefix replay is authorized. The existing local verification and atomic compare-and-swap publication are retained; post-publication independent cut and receipt verification explicitly does not re-solve EVA or replay the full prefix. A verified extension updates the same graph folder and provenance receipt, records the parent revision and leaves earlier data recoverable at the baseline Git commit. Retries skip already extended graphs with matching lineage. A failed graph must not block unrelated assigned graphs. No SNAP or BiqMac numerical work is started by this workflow. Original VM02/23 jobs may finish first; use existing runner serialization, no cancellations. The Amazon acquisition retry 52562667130 also returned HTTP 403. Actual extended coverage is pending workflow execution; the folder name still identifies its initial budget, not necessarily the current budget. Do not pool mixed 1,000/10,000 iteration results for inference before coverage is complete.
