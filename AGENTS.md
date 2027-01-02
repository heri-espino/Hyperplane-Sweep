# Agent instructions

## Owner directive — SNAP experiment008 rounding-only recovery (2027-01-02)

This section has precedence over every older SNAP experiment008 instruction below or elsewhere in the repository. The owner explicitly cancelled retry002 and authorized recovery of its VM-local work. The cancelled run is [53130802148](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/53130802148); its ten jobs are cancelled. Do not rerun the old full-campaign, append, or retry002 workflows.

### Scientific scope — rounding only

- Reuse the already-solved, converged experiment008 EVA rank-100 factors and their existing checksummed checkpoints. **Never call `solve_eva`, start a new EVA solve, or recompute an EVA factor.**
- Continue only the six existing methods: `gw`, `kmeans_nm`, `hs`, `chs`, `phs32`, `phs96`.
- Preserve experiment008's frozen identity: protocol v11, source `e360d8b20aaaec28c767d9013f22ac23660f0e26`, campaign identity `dcee542e438fa78cb801a3de12b180aacfa3c86132b43ddd2344d8152370773b`, rank 100, master seed 2026, seeds 0–30, PCG64, 100-round cap, patience 100, GW patience disabled, 32 CPU workers and one BLAS thread.
- Preserve every existing completed receipt, trajectory, paired start and valid rounding checkpoint. Resume a method from its exact `resume.json`/slot checkpoint. Never silently overwrite a conflicting path or identity.
- Do not run Stage 2: no `verify_campaign`, `verify_published_graph`, EVA replay, rounding replay, independent per-trajectory cut recomputation, campaign re-solve, dashboard build or second verification workflow. The numerical rounding routine's own stopping and terminal checks remain part of the method; publication performs only identity, file-hash and structural checks.
- Skip the two already-complete remote graph bundles (Amazon and DBLP). Never recompute them.

### VM-local durable storage

- Canonical per-VM data root: `%USERPROFILE%\Hyperplane-Sweep\save\`.
- Put experiment008 run state under `%USERPROFILE%\Hyperplane-Sweep\save\runs\snap_dimacs10\experiment008\`, and SNAP input cache under `%USERPROFILE%\Hyperplane-Sweep\save\inputs\snap_dimacs10\`.
- This root is outside the checkout, outside runner temporary storage and outside `%LOCALAPPDATA%`. **Never write experiment data, EVA factors, rounding checkpoints, or trajectories under LocalAppData.** The existing non-admin Conda environment may remain under LocalAppData; it is software, not experiment data.
- Before computation, recover the cancelled run's existing `%LOCALAPPDATA%\Hyperplane-Sweep\runs\snap_dimacs10\experiment008\` and input cache into the save root on the same VM. Move only after a collision-safe merge/check; preserve the original on any mismatch. Never move data between VM identities.
- Create the checkout's ignored `data/cache/snap_dimacs10` junction to the save-root input cache. All EVA factor files, EVA checkpoint JSON, rounding resume slots, final trajectories and receipts remain in the save root after shutdown.
- Do not delete the save root or its checkpoints during cleanup. Do not use runner-temp directories as durable storage.

### Publication cadence

- Append each completed seed-method trajectory to `results/snap_dimacs10/experiment008/partial/gNNN-name/seed-NNN/method/`.
- Commit and push to `main` after **every ten completed trajectories**. Publish the final remainder when a graph/worker finishes. Do not create batch directories.
- Use the append-only temporary-index publisher; never force-push, rewrite existing blobs, or overwrite a conflicting trajectory. Retain original `receipt.json` and `trajectory.npz` bytes.
- SHA-256, frozen graph/factor/source/protocol identity, seed pairing and basic NPZ structure checks are allowed. Do not recompute graph cuts during publication or restore.
- Keep the VM-local terminal rounding checkpoint files as well as the completed trajectory receipts. The EVA factor/checkpoint remains in the VM save directory and is not uploaded as a huge factor blob.

### Required execution path

- Use `.github/workflows/resume-snap-100-rounding-only.yml` and `recovery/experiment008/rounding_only.py` only.
- The adapter calls `run_rounding` directly with the existing factor. It must not call `run_graph`, `run_campaign`, `run_worker`, `solve_eva`, `verify_campaign` or `verify_published_graph`.
- Do not perform CUDA diagnostics or smoke kernels for this CPU-only continuation. Do not reinstall/update Conda, inventory the full environment, poll resources, generate reports, or perform unrelated work. Reuse the provisioned non-admin Conda environment and set 32 Numba workers / one BLAS thread.
- If a graph has no matching saved manifest, converged EVA checkpoint, factor checksum, or local worker assignment, stop that graph and report the missing evidence. **Do not fill gaps by solving EVA again.**
- The experiment008 protocol and numerical source remain frozen. Operational recovery adapters live under `recovery/experiment008/`; they do not alter the numerical source fingerprint.


Read README, HANDOFF, the draft protocol and release gates first. Treat original MaxKCut as read-only development evidence. Never use its old result files as new experimental inputs. Preserve all new evidence, negative outcomes and failure receipts. Do not change the rank, precision, seeds, budget or convergence policy in response to results. Scientific changes require a new protocol version and affected cohort reruns. Avoid automated merge, destructive cleanup and compute launches without authorization. Run tests, document exact commit and environment, commit and push only to the designated new repository after owner access is granted. Do not claim backend equivalence or publication readiness without evidence. Do not store secrets or unbounded binary factors in Git.

Benchmark ranks: G-set prescribed rank, SNAP/DIMACS10 fixed 100. Never silently substitute the prescribed rank for a SNAP graph. E058 is development evidence, with separate diagnostic ranks and start counts; no modification or dispatch of that historical workflow.

## Main-branch infrastructure

The owner authorized the main-branch provisioning workflow. Use it to create or align the user-owned hyperplane-sweep Conda environment after Miniforge is installed, without admin access or system driver changes. Provisioning is branch-independent, never launches scientific experiments and does not authorize changing numerical protocols or merging experiment branches. See docs/VM_PROVISIONING.md.

## SNAP local archives — owner-approved recovery

The owner supplied all 15 original Matrix Market archives in the same OneDrive SNAP folder on each approved VM, under the runner user's profile (OneDrive - Fundacion Universidad de las Americas Puebla/SNAP). Use .github/workflows/snap-local-archives.yml on main, with the exact original numerical source 76d1bc5cfe22516ae908bb05231e662597e486ab. No SuiteSparse HTTP acquisition is needed. The wrapper matches the registry matrix names, accepts .tar/.tar.gz/.tgz, detects gzip by magic bytes, copies the original archive to persistent VM input storage without modifying OneDrive, safely extracts only the expected .mtx member, hashes archive and extracted bytes, and refuses conflicting cached or frozen inputs. The pinned fetch_snap.py then validates dimensions/canonical hashes using the pre-existing matrix, records the archive hash in the registry-derived graph provenance, and runs the unchanged experiment007 task. No numerical code, seed, rank, or source identity changes. All ten original SNAP assignments are retained. Run SNAP only, initial 1,000-iteration cap, patience 100, GW cap-only, 31 seeds, rank 100, physical CUDA, 32 workers, exact reference runtime, independent publication and replay. G-Set 10,000-iteration extensions are untouched. Separate future SNAP budget extension is not dispatched by this workflow. OneDrive files may be online-only placeholders: actual byte access and successful extraction are required before numerical execution. Acquisition and verification receipts are retained in workflow artifacts and graph hashes in the published graph provenance. Keep the original OneDrive archives; do not commit huge raw inputs. The archive availability and SNAP numerical completion are not yet verified. No BiqMac or VM13.

## Manual LiveJournal detached-checkpoint recovery

PCAG103A-02 manual execution reproduced WinError 5 at the destination factor slot after all nine bounded retries. The v10 solver's resume branch retains `old` (the read-only NumPy memmap returned by `load_checkpoint`) in the solver frame after its blockwise copy, so a later two-slot replacement may target a still-mapped file on Windows. The manual log is evidence of the repeated failure, not a direct Windows handle inspection. Use `scripts/recover_livejournal_detached_checkpoint.py` from main, copied outside the pinned clean numerical checkout. This explicit recovery adapter is restricted to VM02 / liveJournal / experiment007, runs a small disposable exact-value, replacement, and corruption-rejection self-test first, verifies the existing committed checkpoint checksum, refuses missing state or active Actions listener/worker, and invokes the same frozen worker arguments. It maps a byte-identical temporary shadow copy with the original checksum/identity-validating loader rather than the live slot; normal numerical operations, seeds, stopping policy, source files, checkpoint schema, and runtime admission are unchanged. It never patches global os.replace or rewrites checkpoint identities. The adapter changes runtime I/O behavior and records its own SHA-256 and parent checkpoint information in the campaign event log and published verification.json (including actual detached loads). The source fingerprint alone does not identify the adapter; retain this operational provenance. Additional disk space and copy time are needed. Normal local independent verification and atomic publication remain mandatory; full remote replay is not automatically run by this manual worker and remains a separate check. Do not start competing VM02 jobs. Other VMs remain untouched. Windows physical self-test and full graph recovery are not yet confirmed. A future canonical source fix should close the original mapping immediately after the copy and support explicit validated checkpoint migration; do not silently modify or relabel existing identities.


## SNAP experiment008 — frozen scientific protocol (historical execution notes)

Experiment008 remains the separate SNAP 100-iteration campaign: protocol v11, frozen numerical source `e360d8b20aaaec28c767d9013f22ac23660f0e26`, campaign identity `dcee542e438fa78cb801a3de12b180aacfa3c86132b43ddd2344d8152370773b`. Its scientific settings are unchanged: 15 SNAP graphs, rank 100, 31 paired seeds 0–30, master seed 2026, six rounding methods, 100 native rounding iterations, patience 100, GW patience disabled, and 32 CPU workers per VM.

The original full workflow solved EVA and then ran rounding, local verification, publication and a remote EVA/rounding replay. That execution path is now **superseded** by the owner directive at the top of this file. Retry002 (Actions run 53130802148) was cancelled on 2027-01-02 after all ten jobs had reached graph execution. No diagnostics artifacts were uploaded because cancellation interrupted the jobs before the diagnostic/upload steps. Recover the existing VM-local files; do not infer that cancellation deleted them.

Only the rounding-only recovery workflow is authorized. Reuse the converged experiment008 EVA factors already present on their original VMs; do not solve EVA, replay EVA, replay rounding, or run Stage 2. Publish raw completed trajectories every ten to `main` with append-only commits. Preserve experiment007 unchanged. The previous 1,000-iteration experiment007 remains the historical high-budget comparison.

The original runner-index mapping remains 02→0, 03→1, 08→2, 15→3, 18→4, 19→5, 20→6, 21→7, 22→8, 23→9. VM13 and BiqMac remain excluded.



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
checkout and outside LocalAppData (for Windows VMs, use
%USERPROFILE%\Hyperplane-Sweep\save\).
Do not commit factor arrays or treat a worker-local checkpoint as a durable
cross-experiment artifact. Reuse is opt-in and requires an exact graph/rank/
numerical-config/RNG/EVA-source identity plus checksum, objective,
unit-norm and stationarity verification. Preserve the original software and
hardware environment in provenance, but do not require an identical thread count
or host merely to reuse a verified factor. Corrupt or incomplete artifacts must
fail closed; never silently overwrite them or trigger a fresh solve. Conda
software may remain under LocalAppData, but experiment data and factors may
not. Read docs/EVA_ARTIFACTS.md before changing the store or its identity rules.

The artifact store is for future campaigns. Do not modify frozen experiment007
or experiment008 workflows, their pinned source commits, or running jobs as
part of this feature. Legacy factors require an explicit, separately audited
migration; they are not automatically imported.


## Experiment008 rounding-only recovery — current operational instructions

Use `.github/workflows/resume-snap-100-rounding-only.yml` only. The workflow first moves the cancelled retry002 data and input cache from LocalAppData into each VM's `%USERPROFILE%\Hyperplane-Sweep\save\` directory, then runs the rounding-only adapter against the frozen numerical checkout. It skips remote-complete Amazon and DBLP. It must never run EVA or Stage 2.

`recovery/experiment008/rounding_only.py` directly calls the existing `run_rounding` function with the saved factor, paired seed, RNG streams, configuration and rounding checkpoint. `recovery/experiment008/append_rounding_results.py` publishes immutable raw trajectories in batches of ten to `results/snap_dimacs10/experiment008/partial/`. The adapter performs identity/checksum/structural checks only; it does not independently recompute cuts or replay algorithms. Keep terminal checkpoints and factors in the per-VM save directory. The Conda environment itself may remain under LocalAppData.

Do not dispatch `.github/workflows/snap-100-iterations.yml`, `.github/workflows/resume-snap-100-experiment008.yml`, or the old `.github/workflows/resume-snap-100-append.yml`; those are obsolete full-pipeline workflows and are removed/disabled. If a local factor, seed identity, or rounding checkpoint is missing or inconsistent, stop and report it. Never start a fresh EVA solve to fill the gap.



### Recovery implementation corrections — Actions run 53306737212

- The Windows validation job passed, and the first ten-VM dispatch successfully migrated each accepted VM's experiment data into `%USERPROFILE%\\Hyperplane-Sweep\\save\\`. No experimental data was written to LocalAppData; the Conda installation remains there.
- The run exposed concurrent fast-forward push contention. `AppendOnlyGit.append` now uses 24 full-jitter exponential-backoff attempts before failing. Keep the temporary-index append-only approach; never force-push. A ten-publisher concurrency regression test is required.
- Some valid experiment008 folders do not contain the redundant `factor_reference.json`. The authoritative factor slot and SHA-256 are in `eva/checkpoint.json`; validate the actual active `factor-{slot}.npy` against that checksum. Do not require the sidecar.
- If the broad package `source_sha256` differs from the frozen campaign fingerprint, retain the original hash in `identity.json` and the immutable publication binding. This alone is not a reason to recompute a converged factor. Require the checkpoint's embedded source hash to equal the graph identity's source hash, checkpoint graph hash and rank to match, VM identity to match, protocol hash to match, active factor checksum to match, and stop reason to be `converged`. The rounding implementation remains pinned to `e360d8b20aaaec28c767d9013f22ac23660f0e26`. Never rewrite the original identity to make hashes agree.
- Current run 53306737212: Windows validation passed; VM15 published one batch of 10 trajectories for rgg_n_2_22 before a later concurrent-push conflict; other jobs exposed the two cases above (VM02 broad source-fingerprint mismatch, VM23 missing redundant factor_reference). Some jobs remained active/queued when this note was written. Preserve their VM-local checkpoints and published blobs. Resume only missing trajectories.
