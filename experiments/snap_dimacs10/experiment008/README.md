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

- Frozen numerical source commit: `e360d8b20aaaec28c767d9013f22ac23660f0e26`
- Source branch: `fix/experiment008-campaign-identity` (branched from `experiment008-snap-100-iterations`)
- The v11 protocol and `scripts/run_snap_100_campaign.py` orchestration entry point are committed on the source branch. The only package-code change from the original v11 source is the campaign-identity normalization fix: worker-local `metadata.archive_sha256` is excluded from the shared identity. EVA, its configuration, and all six rounding implementations are unchanged.
- Main-branch workflow: `.github/workflows/snap-100-iterations.yml`
- Durable graph output: `results/snap_dimacs10/experiment008/graphs/`
- Campaign manifest: `results/snap_dimacs10/experiment008/campaign.json`

The workflow imports the owner-provided Matrix Market archives from the existing OneDrive SNAP folder, validates their bytes and canonical graph identities, and uses the existing user-owned Conda environment. Each graph is locally verified before atomic publication. A separate remote verification re-solves EVA and replays the published rounding trajectories.

The workflow uses all ten approved VMs with stable registry-order sharding. Jobs serialize naturally on each self-hosted runner; experiment007 is not cancelled and may finish before a runner accepts its experiment008 job.

## First dispatch failure and campaign-identity repair

The first dispatch, GitHub Actions run [52876379112](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52876379112), reached the graph-execution step but failed before any EVA or rounding computation. Nine VMs uploaded diagnostic artifacts containing 13 original-archive acquisition receipts and graph-status entries. All 13 graph tasks stopped with the same publication error: the shared `campaign.json` already existed with a different `campaign_identity_sha256`. The tenth job (PCAG103A-02) completed all setup/preflight steps but did not upload its diagnostic artifact; its graph-level receipt is unavailable.

The cause was local cache metadata leaking into the cohort-wide identity. `resolve_graphs()` reads `metadata.archive_sha256` from each VM's local SNAP download manifest. Since each VM imports only its assigned shard, these values differ. The original manifest contained local archive hashes for `adaptive` and `liveJournal`. The worker now excludes `metadata.archive_sha256` in `_stable_record`; archive and extracted-matrix hashes remain preserved in per-graph acquisition receipts and graph provenance.

A regression test creates otherwise identical SNAP records with different local archive/raw/canonical cache hashes and verifies that their campaign identities are identical. The source branch's CPU CI run [52943714920](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52943714920) passed: **110 tests passed**.

The failed initial manifest is preserved as `results/snap_dimacs10/experiment008/campaign-initialization-attempt001.json`. The original dispatch produced no graph bundles; the active `campaign.json` was therefore removed in the same repair commit so the first worker on the corrected source can initialize one canonical manifest. Per-VM diagnostic summaries and all 13 available archive receipts are preserved under `results/snap_dimacs10/experiment008/diagnostics/attempt001/`.

No numerical parameter or protocol setting changed. The 100-iteration cap, patience 100, rank 100, 31 paired seeds, six methods, ten VMs, and CUDA/CPU requirements remain frozen.

## Reproduction and interpretation

1. Inspect the exact protocol at `protocol.yaml` and the frozen source commit above.
2. Run or rerun `.github/workflows/snap-100-iterations.yml` on `main`. It checks out the frozen source SHA rather than a moving branch.
3. Confirm all 15 graph completion markers and campaign identity under `results/snap_dimacs10/experiment008/`.
4. Require successful independent replay and artifact checksum verification before treating a graph as complete.
5. Compare experiment008 with experiment007 by graph, method, and paired seed. Report cut quality and computational cost together; do not pool the two protocols as if they had the same iteration budget.

**Findings:** pending. No quality, speedup, or inferential claim is made until the verified cohort is available.

**Next:** produce a graph-by-method comparison of final cuts, trajectories, CPU time, wall time, and stopping reasons against experiment007. Preserve missing or failed graph-seed-method outcomes explicitly.

 
## Recovery dispatch retry001

The corrected original dispatch is GitHub Actions run
https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52944337055.
At retry dispatch, Amazon and DBLP were complete and independently verified;
PCAG103A-15 remained active. Nine other worker jobs had failed. A separate
recovery workflow,
https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53086751603,
retries only those nine workers while preserving the original v11 numerical
source, protocol, worker indices, campaign identity, graph assignments, seeds,
and local checkpoint paths. It excludes PCAG103A-15 to avoid concurrent access
to its active worker directory. Already published graphs are skipped by the
existing worker; incomplete local graphs resume from their saved checkpoints.

The retry workflow additionally archives compact local verification and
execution receipts for diagnosis. It does not alter the experiment008
scientific protocol or reuse experiment007 factors/checkpoints. Final coverage
remains pending until all 15 graph bundles pass independent verification.


## Recovery attempt retry002 — frozen-source checkpoint shim

Retry001 exposed a Windows EVA checkpoint mapping lock on PCAG103A-23.
See the run artifact 18381375627: the resumed solver retained a read-only
memmap after copying the factor into working storage. Two-slot checkpoint
rotation then failed with WinError 5 when replacing the still-mapped factor.
The resulting missing EVA summary correctly caused independent verification
to fail.

Retry002 is Actions run
https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53130802148.
It resumes the same experiment008 campaign under the original source SHA
e360d8b20aaaec28c767d9013f22ac23660f0e26 and protocol v11. It includes all
ten original worker indices and preserves the frozen numerical settings.
A checksum-recorded runtime shim closes the read-only factor mapping after
the final row is copied. The shim changes no numerical array values or
experiment parameters. Its source is
recovery/experiment008/checkpoint_mmap_release.py, pinned at commit
451ac74d3d94d016ca615ce05a40a7538147d00f. Each worker artifact must contain
the exact patch source and SHA-256 receipt.

A separate source-level repair is available in draft PR #4. Do not use its
new source commit to resume experiment008 because the source fingerprint is
part of the campaign identity. Use that repair for future campaigns after
review/integration. Retry002 was queued at dispatch; check runner pickup and
the shim self-test before interpreting any job as active numerical work.


## Append-only publication for the next execution

Use [Resume SNAP experiment008 — append-only publication](https://github.com/heri-espino/Hyperplane-Sweep/actions/workflows/resume-snap-100-append.yml)
via Run workflow on main. The existing retry002 execution remains untouched.
Push-triggered runs validate the adapter only; a manual dispatch validates
on Linux and Windows before launching the ten original self-hosted workers.

The new adapter appends only newly completed raw seed-method trajectories
to [partial results](../../../results/snap_dimacs10/experiment008/partial/),
one tree per graph with the same seed/method hierarchy as the final bundle.
The Git commit frequency is ten trajectories, not a directory structure.
A fully fresh graph has 18 groups of 10 plus a final 6. Previously completed
local receipts are rescued immediately at the next start; remote receipts
are restored after confirming the exact EVA factor SHA-256. Every trajectory
has an immutable backup.json with file hashes, binding hash and adapter
provenance. Original receipt.json and trajectory.npz bytes are retained,
including directions, iterations, CPU/wall timing and best partition.
The original numerical runner validates restored methods before skipping
them. Final verified results still live in graphs/ and require the complete
186-run cohort plus the original verification/replay.

No numerical parameters or source/campaign identities are changed.
The backup adapter does not upload EVA arrays or in-progress checkpoints.
If VM disks are erased, exact factor recomputation may be necessary.
A different factor or graph identity is rejected. Do not use partial results
as final inferential coverage. Validation and publication wall time is
recorded separately from per-method algorithm clocks.


## Owner-directed recovery after retry002 cancellation (2027-01-02)

The full retry002 workflow [53130802148](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53130802148) was cancelled. All ten jobs were cancelled during graph execution; the diagnostic and artifact-upload steps did not run, and no Actions artifacts were produced. The already-written files are expected to remain on their original VMs and must be recovered there before resuming.

Only Amazon and DBLP have final graph bundles on `main`; no append-only partial trajectories had been published at the time of cancellation. These two complete graphs must be skipped. Local progress on all other assigned graphs must be inventoried from the original VMs rather than inferred from the cancelled workflow logs.

The owner has superseded the previous full-pipeline recovery instructions. Continue only the six rounding methods (GW, KMeansNM, HS, CHS, PHS32, PHS96) for seeds 0–30 using the already-converged experiment008 EVA rank-100 factors. Do not solve/recompute EVA. Do not run Stage 2, `verify_campaign`, `verify_published_graph`, independent EVA/rounding replay, dashboard generation, or per-trajectory cut recomputation during publication. Preserve the frozen v11 numerical settings and identities.

Move experiment data from LocalAppData into the per-VM durable directory `%USERPROFILE%\Hyperplane-Sweep\save\`. The canonical run path is `save/runs/snap_dimacs10/experiment008/`; the input cache is `save/inputs/snap_dimacs10/`. Conda itself may remain in LocalAppData. Keep EVA factors/checkpoints and incomplete rounding checkpoints in the save directory across shutdowns.

The only authorized continuation is `.github/workflows/resume-snap-100-rounding-only.yml` with `recovery/experiment008/rounding_only.py`. Publish append-only completed trajectories to `results/snap_dimacs10/experiment008/partial/` every ten trajectories and flush the final remainder. Keep source/factor/seed identity and SHA-256 checks; do not recompute cuts or replay solvers. If the saved factor or graph/seed identity is missing or inconsistent, stop rather than starting EVA again.


### Replacement workflow status

The rounding-only workflow `.github/workflows/resume-snap-100-rounding-only.yml` is committed. Actions run [53295856202](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53295856202) passed its Windows-hosted validation job, including the durable-save migration test and the no-EVA/no-Stage-2 checks. Its ten VM jobs are queued but have not yet been assigned runners. The save-directory migration and numerical resumption are therefore pending VM pickup; the cancelled run's local files have not yet been moved.


## Owner-directed rounding-only continuation (supersedes full verification)

The owner explicitly directed that experiment008 use the already-converged EVA factors and run only the six rounding methods for seeds 0–30. EVA must not be solved again; Stage 2, independent EVA/rounding replay, per-trajectory cut recomputation and dashboard/report generation are excluded from this continuation. Preserve experiment007 as the separate 1,000-iteration reference.

The replacement workflow is `.github/workflows/resume-snap-100-rounding-only.yml`. Its durable per-VM root is `%USERPROFILE%\\Hyperplane-Sweep\\save\\`; only the Conda software environment may remain under LocalAppData. It publishes immutable trajectory/receipt bytes every ten completed trajectories and flushes the final remainder.

First execution run [53306737212](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53306737212) passed Windows validation and confirmed durable-save migration. It also revealed concurrent push contention, a missing redundant factor-reference sidecar on PCAG103A-23, and a broad source-fingerprint mismatch on PCAG103A-02. The recovery adapters now use jittered append retries and the checkpoint's own active-slot SHA-256; source provenance is retained rather than rewritten. Continue only from saved local checkpoints and remote partial blobs. No new EVA solve is authorized.
