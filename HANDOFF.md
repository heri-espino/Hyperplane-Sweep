# Handoff — development migration

Status: candidate CPU solver and rounding pipeline implemented; historical arc algorithm adapted, not byte-identical. GPU/hybrid implementations are bounded staging prototypes rather than optimized E050 port. No GPU execution in the packaging environment. No real benchmark results generated. Historical remote is unchanged. The previous protocol draft is carried over; it is not wired as a publication configuration yet.

Next: (1) inspect source map and port optimized E050/E057 kernels as appropriate, (2) validate GPU/CPU/memmap numerical and performance agreement, (3) prepare frozen dataset/precision/hardware manifests, (4) implement production scheduler, persistent upload, partial rounding resume, resource pilot, convergence analysis and manuscript generation, (5) freeze version and execute only after sign-off. See docs/RELEASE_GATES.md. See the [nine planned experiments](README.md#experiments). Do not invent results.

Rank correction: use fixed rank 100 on SNAP/DIMACS10, prescribed rank on G-set. Preserve E058 as a distinct external development workflow; use its tested source as a migration reference, not as proof of equivalence of the new solver. The new protocol uses 48 paired starts on both benchmarks, with master seed 2026 and graph/start-specific streams. E058 remains a separate one-start pilot; its earlier planned 30-start extension is superseded for the new repository, not modified on the active branch.

Audit the official Biq Mac archive and references, validate the plotting palette and data, and freeze the proposed 48-start Biq Mac plan before launch. The inference and plotting modules draw on E059. See [Biq Mac and inference provenance](provenance/E059_E061.md).

## VM provisioning on main

Owner authorized centralized Windows environment installation independent of experiment branches. See docs/VM_PROVISIONING.md and .github/workflows/provision-windows.yml. Eight labels: 02, 03, 08, 13, 15, 21, 22, 23. The standalone physical CUDA test is required; VM 13's feature-branch G1 pilot failed with the _rt DLL error (run 52467363201). No numerical results were produced by that pilot. Do not infer readiness until the actual kernel test and campaign-specific release gates pass.

## Active VM pool

Owner retired PCAG103A-13. The seven confirmed alternatives (02, 03, 08, 15, 21, 22, 23) passed provisioning and physical CUDA kernel validation in run 52468161551. The installer on main accepts explicit additional two-digit runner labels; the three additional runners are 18, 19 and 20. All ten are now the default provisioning pool, excluding 13. Do not schedule label 13. Do not treat the successful smoke test as authorization for the definitive scientific campaign.

VM 02 pilot 52471699886 passed physical CUDA, but stopped before EVA at the missing Git executable. Conda-managed Git is now installed and checked by the provisioning workflow. No scientific result was produced in that run.

## Migration baseline correction

Read docs/MIGRATION_BASELINE.md before any further numerical changes. Owner requests preservation of the previously working implementation and raw graph inputs. The input-only import does not authorize a new numerical run or merge. All ten eligible hosts passed provisioning; experiment003 completed EVA and six trajectories but failed timing verification. Preserve the receipt; do not overwrite immutable campaign manifests.

## SNAP local archives — owner-approved recovery

The owner supplied all 15 original Matrix Market archives in the same OneDrive SNAP folder on each approved VM, under the runner user's profile (OneDrive - Fundacion Universidad de las Americas Puebla/SNAP). Use .github/workflows/snap-local-archives.yml on main, with the exact original numerical source 76d1bc5cfe22516ae908bb05231e662597e486ab. No SuiteSparse HTTP acquisition is needed. The wrapper matches the registry matrix names, accepts .tar/.tar.gz/.tgz, detects gzip by magic bytes, copies the original archive to persistent VM input storage without modifying OneDrive, safely extracts only the expected .mtx member, hashes archive and extracted bytes, and refuses conflicting cached or frozen inputs. The pinned fetch_snap.py then validates dimensions/canonical hashes using the pre-existing matrix, records the archive hash in the registry-derived graph provenance, and runs the unchanged experiment007 task. No numerical code, seed, rank, or source identity changes. All ten original SNAP assignments are retained. Run SNAP only, initial 1,000-iteration cap, patience 100, GW cap-only, 31 seeds, rank 100, physical CUDA, 32 workers, exact reference runtime, independent publication and replay. G-Set 10,000-iteration extensions are untouched. Separate future SNAP budget extension is not dispatched by this workflow. OneDrive files may be online-only placeholders: actual byte access and successful extraction are required before numerical execution. Acquisition and verification receipts are retained in workflow artifacts and graph hashes in the published graph provenance. Keep the original OneDrive archives; do not commit huge raw inputs. The archive availability and SNAP numerical completion are not yet verified. No BiqMac or VM13.

## Isolated LiveJournal recovery (experiment007)

Attempt 2 of run 52603551537 failed on PCAG103A-02 (job 163253160683): WinError 5 replacing EVA factor-0.tmp.npy with factor-0.npy. The pinned EVA checkpoint code already calls the bounded atomic_replace helper; the exact reason the replace ultimately failed is unconfirmed. GitHub refuses a single-job rerun while the nine other jobs in that run remain active (HTTP 403). Owner authorized relaunch. Use .github/workflows/resume-snap-livejournal.yml, separate concurrency group, VM02 only, original numerical commit 76d1bc5cfe22516ae908bb05231e662597e486ab and original local graph identity. Recovery requires the existing experiment manifest, committed checkpoint and matching factor SHA-256 before calling the unchanged graph task; reports saved EVA sweep and rounding receipt counts. No fresh EVA solve permitted if checkpoint is missing or corrupted, no changes to numerical code or existing checkpoint files by the wrapper, no cancellations or competing work on the other nine VMs. The existing task continues from valid checkpoints and publishes only on verification. If Windows locking recurs, investigate persistent memmap/file handles before a source-changing fix; preserve the original scientific identity. Actual recovery is pending runner execution.

## Nine-VM recovery after reported PC shutdown

Owner reports the remaining nine PCs were shut down and authorizes relaunch. Original SNAP run 52603551537 attempt 2 still reported nine jobs in progress when checked; VM02 has its own recovery run 52786824276. New workflow .github/workflows/resume-snap-nine-vms.yml uses a separate concurrency group, the same nine original runner labels (03,08,15,18,19,20,21,22,23), original graph assignments (14 instances), original source 76d1bc5cfe22516ae908bb05231e662597e486ab, experiment007, and the existing local-archive and worker logic. Same runner serialization and existing single-writer locks prevent competing numerical writers. No cancellation, VM02 retry, numerical source change, checkpoint deletion, or environment re-solving. Per-graph inventory records manifest, committed factor checksum, EVA sweep and stop reason, completed rounding receipts and resume files. Refuse a fresh solve if an initialized remote graph has lost its manifest or rounding state exists without its factor; verify the committed factor before resuming. Allow first execution of assigned graphs that were genuinely not started. Unverified shutdown or offline runner availability can leave jobs queued; GitHub Actions cannot power on these machines. The original EVA file-lock issue remains possible. No claim of restored checkpoints until runners actually verify them.

## Manual LiveJournal detached-checkpoint recovery

PCAG103A-02 manual execution reproduced WinError 5 at the destination factor slot after all nine bounded retries. The v10 solver's resume branch retains `old` (the read-only NumPy memmap returned by `load_checkpoint`) in the solver frame after its blockwise copy, so a later two-slot replacement may target a still-mapped file on Windows. The manual log is evidence of the repeated failure, not a direct Windows handle inspection. Use `scripts/recover_livejournal_detached_checkpoint.py` from main, copied outside the pinned clean numerical checkout. This explicit recovery adapter is restricted to VM02 / liveJournal / experiment007, runs a small disposable exact-value, replacement, and corruption-rejection self-test first, verifies the existing committed checkpoint checksum, refuses missing state or active Actions listener/worker, and invokes the same frozen worker arguments. It maps a byte-identical temporary shadow copy with the original checksum/identity-validating loader rather than the live slot; normal numerical operations, seeds, stopping policy, source files, checkpoint schema, and runtime admission are unchanged. It never patches global os.replace or rewrites checkpoint identities. The adapter changes runtime I/O behavior and records its own SHA-256 and parent checkpoint information in the campaign event log and published verification.json (including actual detached loads). The source fingerprint alone does not identify the adapter; retain this operational provenance. Additional disk space and copy time are needed. Normal local independent verification and atomic publication remain mandatory; full remote replay is not automatically run by this manual worker and remains a separate check. Do not start competing VM02 jobs. Other VMs remain untouched. Windows physical self-test and full graph recovery are not yet confirmed. A future canonical source fix should close the original mapping immediately after the copy and support explicit validated checkpoint migration; do not silently modify or relabel existing identities.

## Seven-VM SNAP retry isolated from still-running workers

The nine-VM recovery run 52789011599 did not terminate: PCAG103A-15 and PCAG103A-20 remain in progress; seven jobs (03,08,18,19,21,22,23) are failed. GitHub refused `rerun_failed_workflow_run_jobs` with HTTP 403 because the workflow is still running. A separate workflow `.github/workflows/resume-snap-seven-vms.yml` is therefore committed with its own concurrency group and only those seven failed runner labels. It excludes VM02 (separate LiveJournal recovery) and VMs 15/20 (do not duplicate active jobs). It reuses the pinned v10 numerical source `76d1bc5cfe22516ae908bb05231e662597e486ab`, local OneDrive archive import, exact experiment007 assignments, and preflight/recovery inventory. The worker itself verifies remote graph completion and skips already published graphs; otherwise it resumes from the original local manifest/checkpoints or performs a first execution only when no prior local run exists. It does not delete checkpoints or modify numerical settings. Since the older nine-VM run remains open, two active jobs may still publish; the new run excludes those machines. All seven PCs must be powered on and their listeners online. No graph completion is claimed until remote verification succeeds. VM02 still requires manual detached-checkpoint recovery; do not rerun its standard EVA checkpoint path.


## SNAP experiment008 — 100-iteration follow-up

Owner approved a separate SNAP campaign to reduce the rounding ceiling while retaining the original experiment007 as historical high-budget evidence.

- Campaign: `experiment008`; protocol: `hyperplane-sweep-protocol-v11`.
- Frozen source branch: `experiment008-snap-100-iterations`.
- Exact numerical source commit: `a9b1ec46d2c047d5175405be6131ecdd0ac00221`. The branch adds the v11 `configs/protocol.yaml` and `scripts/run_snap_100_campaign.py` orchestration adapter; the `src/hyperplane_sweep/` numerical package and rounding kernels are unchanged.
- SNAP rounding cap: 100 native iterations per method/seed; iteration patience remains 100; GW patience disabled; KMeansNM fixed-point stopping unchanged.
- EVA remains unchanged: rank 100, maximum 10,000 sweeps, same precision, solver, convergence criteria and factor RNG.
- All 15 SNAP/DIMACS10 graphs; 31 paired seeds 0–30; master seed 2026; PCG64; six methods (GW, KMeansNM, HS, CHS, PHS32, PHS96).
- Ten approved VMs; worker count 10 in the v11 campaign identity; 32 CPU workers for rounding and one BLAS thread per VM; physical CUDA required for EVA.
- Workflow: `.github/workflows/snap-100-iterations.yml`; durable output: `results/snap_dimacs10/experiment008/`; protocol and experiment record: `experiments/snap_dimacs10/experiment008/`.

The previous 1,000-iteration experiment007 remains untouched at `experiments/snap_dimacs10/iterations1000-patience100-seeds31/`. Experiment008 has a new campaign identity and must not resume experiment007 checkpoints or factors; it recomputes one EVA factor per graph under the unchanged configuration. The workflow imports the same owner-provided OneDrive archives, validates their bytes and canonical graph identities, and uses the existing non-admin Conda environment. Each graph is locally verified, atomically published, then independently re-solved/replayed from the remote bundle. Expected complete coverage is 2,790 method/seed trajectories over 15 graphs. No quality or runtime conclusions until verification passes.

At the last status inspection, experiment007 runs 52789011599 and 52856825106 still had active jobs. Experiment008 must not cancel them. Its workflow uses a separate concurrency group, so its ten jobs queue on each self-hosted runner until the old job on that machine releases it. Runner-index map: 02→0, 03→1, 08→2, 15→3, 18→4, 19→5, 20→6, 21→7, 22→8, 23→9. VM13 and BiqMac remain excluded.



## Experiment008 — first dispatch failure and identity repair

The first v11 dispatch was run 52876379112. All ten jobs reached the SNAP graph
step after the preceding source, Conda, CPU, CUDA, hardware-inventory and cache
setup steps. Nine VMs uploaded artifacts with 13 acquisition receipts and 13
graph-status failures. Every graph task failed at campaign-manifest registration
with `PublicationError: ... different campaign_identity_sha256`. The error
occurred before the graph execution loop, so there is no verified EVA solve,
rounding trajectory, or completed graph bundle from this attempt. PCAG103A-02
completed steps 1–12 but did not upload its artifact; do not infer its missing
graph-level receipt.

Root cause: `_stable_record` retained `metadata.archive_sha256` from each
worker's local `download_manifest.json`. Because each VM imports only its
assigned graph shard, local cache manifests differ. The canonical fix is in
source commit `e360d8b20aaaec28c767d9013f22ac23660f0e26` on branch
`fix/experiment008-campaign-identity`: exclude only that worker-local field
from the shared campaign identity, retaining archive and extracted-matrix
checksums in per-graph receipts/provenance. The regression test compares two
campaign identities with different worker-local archive/raw/canonical hashes.
CPU CI run 52943714920 passed with 110 tests.

The initial manifest (identity
`203184196c1fe7e84b8c3bf68d06c5cf0e1eec153a9294e6c71215a1bd607705`) is
preserved as `campaign-initialization-attempt001.json`. The attempt produced
zero graph bundles, verified by the main-branch tree. The active
`campaign.json` was removed atomically with that backup so the corrected first
worker can publish a fresh shared manifest. Nine VMs' diagnostic summaries and
13 archive receipts are retained under
`results/snap_dimacs10/experiment008/diagnostics/attempt001/`.

The main workflow now pins the tested source commit above. The v11 numerical
protocol is unchanged: SNAP rank 100, 31 seeds 0–30, master seed 2026, six
methods, 100-iteration cap, patience 100, ten VMs, 32 CPU workers, one BLAS
thread, and physical CUDA for EVA. Do not reuse experiment007 checkpoints or
change numerical settings. The corrected dispatch is initiated by the workflow
pin update; inspect its new run and confirm all ten VMs before claiming execution.


## Reusable EVA artifact store — feature branch

Owner clarified that the current EVA solves have already completed; do not
re-solve them merely to test this storage feature. The next engineering task is
to make future rounding campaigns reuse a verified factor rather than rerun
EVA.

- Feature branch: feature/eva-artifact-reuse, based on main at
  f8219e63acd316a6951697c56b815e3573180019.
- New EVAArtifactStore and solve_eva_cached APIs store converged factors in
  immutable, content-addressed directories outside Git.
- Identity binds graph hash, resolved rank, mathematical EVA configuration,
  initial RNG state and EVA-only source fingerprint. Software, thread and
  machine metadata remain provenance but do not prevent a verified factor from
  being reused on another compatible host. Rounding-only code changes do not
  invalidate the factor.
- Every load checks factor checksum, graph/config/RNG/source identity, objective,
  unit-norm feasibility and stationarity. Corrupt or incomplete artifacts fail
  closed. No silent overwrite or automatic fallback solve.
- run_graph accepts an explicit eva_store and a factor_master independent of
  the rounding master seed; the CLI exposes --eva-store, --master and
  --factor-master (or HYPERPLANE_SWEEP_EVA_STORE).
- docs/EVA_ARTIFACTS.md documents identity, persistence, usage, transfer and
  limitations. Factor arrays remain outside Git.
- Existing experiment007/008 workflows and pinned numerical commits are
  intentionally unchanged. No active run is cancelled or modified.
- Legacy factors from prior VM-local run directories are not auto-imported.
  If needed, build a separate audited importer using their original receipts,
  factor checksums and graph identities.
- Validation is pending the feature-branch CI run. Do not merge this branch
  without owner authorization.

 
## Experiment008 — retry001 recovery dispatch

The corrected v11 experiment008 run is 52944337055 (source campaign commit
e360d8b20aaaec28c767d9013f22ac23660f0e26). At the latest inspection,
Amazon and DBLP are complete and independently verified (2/15 graphs).
PCAG103A-15 remains active on its original assigned work. The other nine
workers had completed with failed job conclusions; their graph-execution
steps were cancelled on eight hosts, while PCAG103A-23 attempted liveJournal
and reported verification_failed. Its uploaded artifact confirms the failure
occurred after local graph execution began; the detailed local verification
receipt was not included in the original artifact.

A recovery-only workflow was added on main:
.github/workflows/resume-snap-100-experiment008.yml, run 53086751603
(retry001). It retries only the nine failed labels 02,03,08,18,19,20,21,22,23
and preserves their original worker indices 0,1,2,4,5,6,7,8,9. PCAG103A-15
is deliberately excluded while its original job remains active. The retry
uses the same source SHA, v11 protocol, 100 rounding-iteration cap, 31 seeds,
six methods, rank-100 EVA, 32 CPU workers, one BLAS thread and physical CUDA
requirement. It does not create a new scientific campaign or change numerical
parameters.

The existing worker checks remote completion and skips already published
graphs; otherwise it resumes the same worker-local checkpoints under the same
worker identity. A retry workflow concurrency group distinct from the original
run allows the nine non-overlapping hosts to proceed while PCAG103A-15 remains
active. The retry workflow also uploads compact local verification, coverage,
execution and event receipts (not large factor/trajectory arrays) so any
verification failure can be diagnosed. Preserve all attempt artifacts and
do not overwrite completed graph bundles. The original run and experiment007
remain untouched.


## Experiment008 retry002 — Windows EVA checkpoint recovery

Retry001 (Actions run 53086751603) failed. Its PCAG103A-23 artifact
18381375627 showed WinError 5 when the two-slot EVA checkpoint writer tried
to replace factor-0.npy / factor-1.npy. The solver retained a read-only
NumPy memmap from load_checkpoint after copying it into its writable working
factor. When checkpoint rotation returned to that mapped slot, Windows
refused the atomic replacement. The missing eva_summary.json was a downstream
consequence; independent verification correctly rejected the incomplete
graph. This is not a CUDA initialization or numerical convergence failure.

A source-level fix and tests are preserved in draft PR #4
(fix/windows-checkpoint-mmap-close -> fix/experiment008-campaign-identity).
It closes the mapped factor after bounded chunked restore. CPU CI run
53130421969 passed 112 tests and compileall. That source change changes the
source fingerprint and campaign identity, so it must NOT be applied directly
to the existing experiment008 local checkpoints.

The current recovery run is retry002, Actions run 53130802148. It retains the
frozen experiment008 source commit e360d8b20aaaec28c767d9013f22ac23660f0e26,
protocol v11, original campaign identity, 31 seeds, six methods, rank-100
SNAP EVA, 100-iteration rounding cap, patience 100, 32 workers and original
worker indices. It targets all ten VMs (02,03,08,15,18,19,20,21,22,23).
A separate runtime-only shim from recovery/experiment008/
checkpoint_mmap_release.py closes the mmap after the final copied row without
changing numerical values. Its exact commit and SHA-256 are recorded in each
worker's uploaded evidence artifact. The original local worker directories and
checkpoints are reused; remote-completed graph bundles are skipped.

At dispatch, retry002 jobs were queued and waiting for their matching
self-hosted runners. Do not interpret queued jobs as numerical execution.
Monitor run 53130802148, confirm the shim self-test passes on every worker
before graph execution, and preserve all per-VM diagnostics. The experiment
remains incomplete until all 15 remote graph bundles pass independent
verification.


## Experiment008 next execution: append-only recovery

Owner requested an append-only result tree with publication after ten
completed seed-method trajectories rather than waiting for all 186. The
new workflow is `.github/workflows/resume-snap-100-append.yml`. Dispatch it
manually on main after the current retry002 run 53130802148 terminates.
Do not rerun the historical workflow expecting new behavior. A push only
runs Linux/Windows validation jobs; manual dispatch requires those jobs
to pass before the ten original VM assignments start. The workflow shares
retry002's concurrency group and does not cancel the active run.

Numerical source and protocol remain frozen (e360d8b20aaaec28c767d9013f22ac23660f0e26,
v11, campaign identity dcee542e438fa78cb801a3de12b180aacfa3c86132b43ddd2344d8152370773b).
The existing mmap release adapter remains in use. The new operational
adapter and tests live under recovery/experiment008/. Git plumbing stages
only new blobs through an isolated temporary index, so the frozen numerical
checkout is unchanged. Every graph has one partial tree under
results/snap_dimacs10/experiment008/partial/gNNN-name/. Original seed files,
raw trajectory.npz and receipt.json are immutable; per-method backup.json
binds checksums and adapter provenance to binding.json. There are 18 groups
of ten and a final group of six for a new 186-run graph; on resume, any
prior completed but unpublished local receipts are flushed immediately.
Existing remote paths with different bytes fail closed; concurrent pushes
retry from the latest main without force-pushing.

After EVA converges, the adapter checks its factor SHA-256, campaign/graph/
source/protocol/seed identities, raw payload checksums and independently
recomputes each final cut. Remote partial receipts are restored before
the original runner enters its seed loop. The original runner retains its
identity and score validation and skips restored completed methods. Timing
for backup validation and publication is logged separately in
partial_publication_finished events; original algorithm receipt timings
are untouched, while total active graph elapsed time includes recovery I/O.
Final graph bundle and independent EVA/rounding replay requirements remain
unchanged. No COMPLETED.json is created in partial trees.

Limitations: no EVA factor or in-flight rounding checkpoint is uploaded.
A wiped disk may require exact factor recomputation; factor or machine
identity differences block restoration, rather than mixing trajectories.
No partial results are guaranteed durable before their remote commit.
An abrupt shutdown cannot flush the final remainder. A manual run may
start only after the new workflow's regression validation passes; physical
VM integration remains unverified at implementation time.


## Owner-directed SNAP experiment008 rounding-only recovery — 2027-01-02

The owner explicitly cancelled the full retry002 workflow and authorized recovery of its VM-local state. Actions run [53130802148](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53130802148) is completed with conclusion `cancelled`; all ten jobs are cancelled. The jobs were interrupted during the graph-execution step, before the diagnostic/upload steps, so the Actions run has no uploaded artifacts. The cancellation does not itself delete the files already written on each VM.

At cancellation, GitHub `main` contained only two final graph bundles: Amazon and DBLP. The experiment008 append-only partial-results tree contained zero files. Skip those two completed graphs; recover the other graph work from each original VM. Do not assume any unreported local trajectory count.

**Current scope:** only GW, KMeansNM, HS, CHS, PHS32 and PHS96 for the existing 31 paired seeds. Reuse each graph's existing converged EVA rank-100 factor and its checkpoint. Do not call EVA, the full campaign runner, local campaign verification, remote graph verification, or replay. No Stage 2. The scientific identity remains protocol v11, source `e360d8b20aaaec28c767d9013f22ac23660f0e26`, campaign `dcee542e438fa78cb801a3de12b180aacfa3c86132b43ddd2344d8152370773b`, master seed 2026, seeds 0–30, 100-round cap/patience, six methods and 32 CPU workers.

**Storage:** the canonical per-VM data path is `%USERPROFILE%\Hyperplane-Sweep\save\`. Move the existing experiment008 run directory and SNAP input cache out of `%LOCALAPPDATA%\Hyperplane-Sweep\` into this save root, collision-checking before removing any old copy. The Conda environment may remain under LocalAppData; no experimental files may. Keep the EVA factor/checkpoint and rounding resume slots in the save directory across VM shutdowns. The checkout cache path is an ignored junction into the save-root input cache.

**Publication:** commit and push every ten completed trajectories to `main`, plus the final remainder. Use append-only publication and retain original receipt/trajectory bytes. Publication may check frozen identities, SHA-256 and basic NPZ structure; do not independently recompute cuts or replay any solver.

The recovery adapter is `recovery/experiment008/rounding_only.py`, using `recovery/experiment008/append_rounding_results.py`. The only authorized execution workflow is `.github/workflows/resume-snap-100-rounding-only.yml`. It must use the existing non-admin Conda environment, the original ten-VM assignment, 32 Numba workers and one BLAS thread. It must not run CUDA smoke tests, reinstall packages, collect full hardware inventories, build reports, or start Stage 2.

The old full workflows `.github/workflows/snap-100-iterations.yml`, `.github/workflows/resume-snap-100-experiment008.yml`, and `.github/workflows/resume-snap-100-append.yml` are superseded and must not be dispatched. Do not resume experiment007 or start BiqMac as part of this recovery.

**Next:** validate the recovery adapter and append-only publisher in CI; then add/enable the rounding-only workflow. Its first step on every VM must recover and verify the local save directory before starting any rounding method. If a graph has no matching saved manifest, converged factor/checkpoint or matching seed identity, stop that graph—never solve EVA again.


### Replacement workflow status

The replacement workflow is committed at `.github/workflows/resume-snap-100-rounding-only.yml` and Actions run [53295856202](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53295856202). Its Windows-hosted validation job passed, including the migration test, append-only transport tests and the no-EVA/no-Stage-2 AST checks. All ten self-hosted VM jobs are currently queued and have not yet been assigned a runner. Therefore the per-VM migration has not yet executed; the source data remains in each VM's old LocalAppData location until that VM accepts its job. Do not claim numerical resumption or file migration until the runner logs confirm those steps.


## Rounding-only recovery run 53306737212 — first execution diagnosis

The replacement workflow's Windows validation passed, including the migration, append-only and no-EVA/no-Stage-2 tests. The VM jobs confirmed that migration into `%USERPROFILE%\\Hyperplane-Sweep\\save\\` works; the Conda environment remains in LocalAppData, but experimental data is under the durable save root.

The first run exposed three recovery-adapter issues:
1. Multiple VMs attempted fast-forward commits to `main` at nearly the same time. VM15 successfully published a batch of 10 trajectories for `rgg_n_2_22`, then a later publication attempt exhausted the old synchronized retry loop. The append publisher was changed to 24 full-jitter exponential-backoff attempts. A ten-client local bare-repository regression test now exercises the same race.
2. PCAG103A-23's saved graph folder lacks the redundant `factor_reference.json` sidecar even though the EVA factor slots and checkpoint are present. The adapter now treats `eva/checkpoint.json` as authoritative and verifies the actual active factor file's SHA-256 against it.
3. PCAG103A-02 reported a mismatch between the broad package source fingerprint in its saved graph identity and the frozen campaign fingerprint. The adapter now preserves the original fingerprint instead of rewriting it. It still requires the embedded EVA checkpoint identity to agree with the graph identity, machine, graph hash, rank, protocol and converged state. The rounding source remains pinned to the campaign's frozen source commit. This is provenance-preserving reuse, not a fresh EVA solve.

The old run's completed local trajectories and method checkpoints remain in each VM's durable save directory. Do not restart completed methods. Do not run EVA or Stage 2. Re-dispatch only after the updated adapter and ten-publisher concurrency test pass CI. Existing remote partial commits are immutable and must be reused, not overwritten.
