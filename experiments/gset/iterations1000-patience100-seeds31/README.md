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
