# Agent instructions

Read README, HANDOFF, the draft protocol and release gates first. Treat original MaxKCut as read-only development evidence. Never use its old result files as new experimental inputs. Preserve all new evidence, negative outcomes and failure receipts. Do not change the rank, precision, seeds, budget or convergence policy in response to results. Scientific changes require a new protocol version and affected cohort reruns. Avoid automated merge, destructive cleanup and compute launches without authorization. Run tests, document exact commit and environment, commit and push only to the designated new repository after owner access is granted. Do not claim backend equivalence or publication readiness without evidence. Do not store secrets or unbounded binary factors in Git.

Benchmark ranks: G-set prescribed rank, SNAP/DIMACS10 fixed 100. Never silently substitute the prescribed rank for a SNAP graph. E058 is development evidence, with separate diagnostic ranks and start counts; no modification or dispatch of that historical workflow.

## Main-branch infrastructure

The owner authorized the main-branch provisioning workflow. Use it to create or align the user-owned hyperplane-sweep Conda environment after Miniforge is installed, without admin access or system driver changes. Provisioning is branch-independent, never launches scientific experiments and does not authorize changing numerical protocols or merging experiment branches. See docs/VM_PROVISIONING.md.

## SNAP local archives — owner-approved recovery

The owner supplied all 15 original Matrix Market archives in the same OneDrive SNAP folder on each approved VM, under the runner user's profile (OneDrive - Fundacion Universidad de las Americas Puebla/SNAP). Use .github/workflows/snap-local-archives.yml on main, with the exact original numerical source 76d1bc5cfe22516ae908bb05231e662597e486ab. No SuiteSparse HTTP acquisition is needed. The wrapper matches the registry matrix names, accepts .tar/.tar.gz/.tgz, detects gzip by magic bytes, copies the original archive to persistent VM input storage without modifying OneDrive, safely extracts only the expected .mtx member, hashes archive and extracted bytes, and refuses conflicting cached or frozen inputs. The pinned fetch_snap.py then validates dimensions/canonical hashes using the pre-existing matrix, records the archive hash in the registry-derived graph provenance, and runs the unchanged experiment007 task. No numerical code, seed, rank, or source identity changes. All ten original SNAP assignments are retained. Run SNAP only, initial 1,000-iteration cap, patience 100, GW cap-only, 31 seeds, rank 100, physical CUDA, 32 workers, exact reference runtime, independent publication and replay. G-Set 10,000-iteration extensions are untouched. Separate future SNAP budget extension is not dispatched by this workflow. OneDrive files may be online-only placeholders: actual byte access and successful extraction are required before numerical execution. Acquisition and verification receipts are retained in workflow artifacts and graph hashes in the published graph provenance. Keep the original OneDrive archives; do not commit huge raw inputs. The archive availability and SNAP numerical completion are not yet verified. No BiqMac or VM13.

## Manual LiveJournal detached-checkpoint recovery

PCAG103A-02 manual execution reproduced WinError 5 at the destination factor slot after all nine bounded retries. The v10 solver's resume branch retains `old` (the read-only NumPy memmap returned by `load_checkpoint`) in the solver frame after its blockwise copy, so a later two-slot replacement may target a still-mapped file on Windows. The manual log is evidence of the repeated failure, not a direct Windows handle inspection. Use `scripts/recover_livejournal_detached_checkpoint.py` from main, copied outside the pinned clean numerical checkout. This explicit recovery adapter is restricted to VM02 / liveJournal / experiment007, runs a small disposable exact-value, replacement, and corruption-rejection self-test first, verifies the existing committed checkpoint checksum, refuses missing state or active Actions listener/worker, and invokes the same frozen worker arguments. It maps a byte-identical temporary shadow copy with the original checksum/identity-validating loader rather than the live slot; normal numerical operations, seeds, stopping policy, source files, checkpoint schema, and runtime admission are unchanged. It never patches global os.replace or rewrites checkpoint identities. The adapter changes runtime I/O behavior and records its own SHA-256 and parent checkpoint information in the campaign event log and published verification.json (including actual detached loads). The source fingerprint alone does not identify the adapter; retain this operational provenance. Additional disk space and copy time are needed. Normal local independent verification and atomic publication remain mandatory; full remote replay is not automatically run by this manual worker and remains a separate check. Do not start competing VM02 jobs. Other VMs remain untouched. Windows physical self-test and full graph recovery are not yet confirmed. A future canonical source fix should close the original mapping immediately after the copy and support explicit validated checkpoint migration; do not silently modify or relabel existing identities.


## SNAP experiment008 — owner-approved 100-iteration follow-up

Experiment007 remains the immutable 1,000-iteration SNAP reference. Do not cancel it, overwrite its results, relabel its receipts, or delete its local checkpoints. The separate follow-up is experiment008, protocol v11, frozen numerical source commit `a9b1ec46d2c047d5175405be6131ecdd0ac00221` on branch `experiment008-snap-100-iterations`. The only algorithm-budget change from v10 is SNAP's maximum rounding iterations: 1,000 → 100. The branch also adds `scripts/run_snap_100_campaign.py` as a standalone orchestration adapter; the `src/hyperplane_sweep/` package is unchanged. SNAP patience remains 100, GW patience remains disabled, KMeansNM fixed-point stopping remains enabled, and EVA rank 100 / 10,000-sweep cap / convergence tolerances / precision / RNG / seeds / six methods are unchanged. Protocol v11 sets `execution.worker_count_default: 10` to record the ten approved VMs used by this cohort; CPU rounding remains 32 workers per VM and BLAS remains one thread.

Use only `.github/workflows/snap-100-iterations.yml` for experiment008. It checks out the exact source SHA above, uses the existing user-owned Conda environment and owner-provided OneDrive archives, and publishes to `results/snap_dimacs10/experiment008/`. The protocol snapshot and experiment record are under `experiments/snap_dimacs10/experiment008/`. Runner-index mapping is 02→0, 03→1, 08→2, 15→3, 18→4, 19→5, 20→6, 21→7, 22→8, 23→9. All ten must pass the same physical-CUDA, 32-thread, clock, hardware and environment-reference checks; never relax a failed preflight.

Experiment008 is a separate campaign identity and must not resume experiment007 checkpoints or factors. It solves EVA once per graph under the unchanged rank-100 configuration, then runs the 100-iteration rounding cohort. Require local verification, atomic graph publication, remote artifact checksums, and independent EVA/rounding replay. Expected coverage is 15 graphs × 31 seeds × 6 methods = 2,790 trajectories. Compare experiment008 with experiment007 by graph/method/paired seed and report quality together with CPU and wall time. No result or speedup claim until the graph bundle and independent replay both pass.

At the latest inspection, experiment007 recovery runs 52789011599 (two VM jobs still active) and 52856825106 (seven VM jobs active) had not terminated. Do not cancel them to make room for experiment008. The new workflow has a separate concurrency group; jobs will wait for their assigned self-hosted runners to become idle. VM13 remains excluded. BiqMac remains excluded.



## Shared campaign identity and worker-local caches

Campaign identity must bind cohort-wide immutable inputs, not worker-local acquisition
state. In the SNAP worker, exclude `metadata.archive_sha256` from
`_stable_record`/the shared `selected_graphs` snapshot: each VM imports only its
assigned archive shard, so its local download-manifest entries differ. The raw and
canonical graph hashes are also worker-local before graph loading and must remain
outside the shared campaign identity. Preserve archive, extracted-matrix, raw and
canonical hashes in the per-graph acquisition receipts and graph provenance.
Never weaken source, protocol, registry, seed, hardware, software, or numerical
configuration checks to resolve a campaign identity conflict. Add a regression
test proving different local cache manifests produce the same cohort identity.


## Reusable EVA factors

For new experiments that are explicitly configured to reuse EVA, use
EVAArtifactStore / solve_eva_cached and a persistent path outside the Git
checkout (for Windows VMs, normally under %LOCALAPPDATA%\Hyperplane-Sweep\).
Do not commit factor arrays or treat a worker-local checkpoint as a durable
cross-experiment artifact. Reuse is opt-in and requires an exact graph/rank/
numerical-config/RNG/EVA-source identity plus checksum, objective,
unit-norm and stationarity verification. Preserve the original software and
hardware environment in provenance, but do not require an identical thread count
or host merely to reuse a verified factor. Corrupt or incomplete artifacts must
fail closed; never silently overwrite them or trigger a fresh solve. Read
docs/EVA_ARTIFACTS.md before changing the store or its identity rules.

The artifact store is for future campaigns. Do not modify frozen experiment007
or experiment008 workflows, their pinned source commits, or running jobs as
part of this feature. Legacy factors require an explicit, separately audited
migration; they are not automatically imported.


## Experiment008 append-only trajectory recovery (owner-approved)

For the next execution of experiment008, use the manual-only
`.github/workflows/resume-snap-100-append.yml` on main, NOT the historical
retry002 rerun button. Its push trigger runs only hosted validation; the ten
VM jobs require workflow_dispatch and passing Linux/Windows tests. The
current retry002 run is not cancelled or modified. The recovery dispatch
shares retry002's workflow concurrency group.

Keep frozen source e360d8b20aaaec28c767d9013f22ac23660f0e26 and campaign
dcee542e438fa78cb801a3de12b180aacfa3c86132b43ddd2344d8152370773b.
The operational adapter `recovery/experiment008/append_rounding_results.py`
runs outside the pinned checkout. It appends new raw seed-method files to
`results/snap_dimacs10/experiment008/partial/gNNN-name/seed-NNN/method/`
in atomic groups of ten, plus a final remainder and immediate rescue of
existing local receipts. Do not create batch folders or change existing
receipt/trajectory bytes. Retain SHA-256, seed artifacts, graph/factor/source
identity and adapter provenance. Use a temporary Git index and non-force
fast-forward pushes; conflicting paths must fail closed.

Partial results are backup evidence, not verified final graph bundles.
After a matching converged EVA factor is available, restore original raw
receipts and trajectories, verify checksums/identity and independent cuts,
and let the unchanged numerical runner validate and skip them. A different
factor or graph identity must not reuse them. SNAP factor arrays remain
local; disk reset can require exact EVA recomputation, and a different
machine identity requires explicit migration. Final graph publication and
full independent replay are unchanged. Never silently relax these checks
or count partial records as final coverage. The adapter records its hash and
dispatch commit in durable per-trajectory backup manifests.
