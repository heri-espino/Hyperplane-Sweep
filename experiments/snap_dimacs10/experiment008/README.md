# SNAP/DIMACS10 experiment008 — 100-iteration rounding cap

**Status:** approved; execution is dispatched through the dedicated GitHub Actions workflow. Results remain pending until every graph bundle passes publication and verification.

## Purpose

The experiment007 SNAP cohort used a 1,000-native-iteration rounding ceiling and is taking too long for the full 15-graph, 31-seed, six-method workload. Experiment008 reduces the SNAP rounding ceiling to 100 iterations while preserving experiment007 as an immutable, higher-budget reference.

This is a new campaign and protocol version. It does not overwrite, relabel, delete, or resume experiment007 data.

## Frozen design

| Parameter | experiment008 |
|---|---|
| Benchmark | All 15 SNAP/DIMACS10 graphs |
| EVA embedding rank | 100 |
| EVA maximum sweeps | 10,000 (unchanged) |
| EVA solver and convergence tests | Unchanged from v10 |
| Rounding methods | GW, KMeansNM, HS, CHS, PHS32, PHS96 |
| Rounding seeds | 31 paired starts, IDs 0–30 |
| Master seed | 2026 |
| RNG | PCG64; method-specific streams |
| Maximum native rounding iterations | **100 per method and seed** |
| Iteration patience | 100 |
| GW patience | Disabled; GW is limited by the 100-iteration cap |
| KMeansNM | Retains its fixed-point stopping condition |
| Rounding hardware | 32 CPU workers; one BLAS thread |
| Production EVA | Physical NVIDIA CUDA; no CPU fallback |
| VM pool | Ten approved Windows self-hosted runners |
| Campaign ID | `experiment008` |
| Protocol | `hyperplane-sweep-protocol-v11` |

The 100-iteration ceiling applies to every rounding method. The patience threshold remains 100; it is not an additional 100 iterations beyond the cap. EVA remains unchanged and is solved once per graph under the same rank-100 configuration. Experiment008 does not import experiment007 checkpoints or silently reuse its local factors.

Expected coverage is 15 × 31 × 6 = **2,790 trajectories**, subject to explicit early fixed-point or failure outcomes. Wall time is recorded as telemetry and is not a scientific stopping condition.

## Historical comparison

The original 1,000-iteration experiment remains at:

- `experiments/snap_dimacs10/iterations1000-patience100-seeds31/`
- Original campaign identity: `experiment007`
- Original source: `76d1bc5cfe22516ae908bb05231e662597e486ab`
- Original protocol: `hyperplane-sweep-protocol-v10`

Do not delete or overwrite these records. The two campaigns have different protocol hashes and result locations.

## Source and execution

- Frozen numerical source commit: `a9b1ec46d2c047d5175405be6131ecdd0ac00221`
- Source branch: `experiment008-snap-100-iterations`
- The v11 protocol and `scripts/run_snap_100_campaign.py` orchestration entry point are committed on the experiment branch. The `src/hyperplane_sweep/` numerical package, EVA solver, and six rounding implementations are unchanged from v10.
- Main-branch workflow: `.github/workflows/snap-100-iterations.yml`
- Durable graph output: `results/snap_dimacs10/experiment008/graphs/`
- Campaign manifest: `results/snap_dimacs10/experiment008/campaign.json`

The workflow imports the owner-provided Matrix Market archives from the existing OneDrive SNAP folder, validates their bytes and canonical graph identities, and uses the existing user-owned Conda environment. Each graph is locally verified before atomic publication. A separate remote verification re-solves EVA and replays the published rounding trajectories.

The workflow uses all ten approved VMs with stable registry-order sharding. Jobs serialize naturally on each self-hosted runner; experiment007 is not cancelled and may finish before a runner accepts its experiment008 job.

## Reproduction and interpretation

1. Inspect the exact protocol at `protocol.yaml` and the frozen source commit above.
2. Run or rerun `.github/workflows/snap-100-iterations.yml` on `main`. It checks out the frozen source SHA rather than a moving branch.
3. Confirm all 15 graph completion markers and campaign identity under `results/snap_dimacs10/experiment008/`.
4. Require successful independent replay and artifact checksum verification before treating a graph as complete.
5. Compare experiment008 with experiment007 by graph, method, and paired seed. Report cut quality and computational cost together; do not pool the two protocols as if they had the same iteration budget.

**Findings:** pending. No quality, speedup, or inferential claim is made until the verified cohort is available.

**Next:** produce a graph-by-method comparison of final cuts, trajectories, CPU time, wall time, and stopping reasons against experiment007. Preserve missing or failed graph-seed-method outcomes explicitly.
