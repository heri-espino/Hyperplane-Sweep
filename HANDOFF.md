# Handoff — Hyperplane-Sweep deterministic G-Set/SNAP campaign

**Active protocol:** `configs/protocol.yaml` (`hyperplane-sweep-protocol-v7`)

## Current objective and scope

The immediate task is a physical-GPU integration pilot on PCAG103A-13:

- Benchmark: G-Set.
- Graph: G1 only.
- Rounding seed ID: 0 only (the canonical full cohort remains IDs 0–30).
- Methods: GW, KMeansNM, HS, CHS, PHS32 and PHS96.
- One EVA factor per graph, shared by all six methods.
- Publication target: repository `main`, one atomic commit for the complete graph bundle.
- BiqMac is explicitly excluded from this pilot and from the current G-Set/SNAP campaign. Its registry and separate implementation remain in the repository but must not be invoked.

The pilot is `results/gset/experiment001/`. It is an infrastructure/reproducibility test, not a statistical cohort. The exact source commit/tree SHA and protocol, Conda, pip and hardware checksums are retained in an immutable source receipt; no remote source tag is required. The pre-existing generic tag `hyperplane-sweep-experiment001-source` points to the pre-campaign `main` commit and must not be retargeted or reused. After the pilot passes, the full G-Set campaign uses `experiment002` (all 71 graphs, seeds 0–30). SNAP/DIMACS10 has its own benchmark-scoped campaign ID and uses rank 100.

## Canonical scientific design

- Master seed: 2026, separate from seed IDs.
- Rounding seed IDs: exactly 0–30 for definitive experiments.
- Random streams: NumPy PCG64 with stable SeedSequence entropy
  `(master_seed, dataset_id, graph_id, factor_start, seed_id, stream_id, method_code)`.
- Python's process-randomized `hash()` is forbidden.
- EVA initialization uses its dedicated factor stream; paired rounding starts share the same seed-specific initial normal and partition. Proposal/fallback streams are method-specific.
- G-Set rank: `min(n, ceil(sqrt(2*(n+1))) )`.
- SNAP/DIMACS10 rank: exactly 100.
- EVA factor storage: float32; local-field/objective accumulation: float64.
- Production EVA requires physical NVIDIA CUDA. No CPU fallback, simulator, hybrid EVA, rank reduction or precision reduction.
- Rounding uses 32 CPU workers and one BLAS thread.
- PHS32 is one 32-candidate batch; PHS96 is three waves of 32. Candidate results are reduced in proposal order, not thread-completion order.

### G-Set/SNAP stopping policy (protocol v7)

- GW, HS, CHS, PHS32 and PHS96 stop after 10 consecutive native iterations without incumbent improvement.
- KMeansNM stops at a fixed point.
- Maximum native iterations: 500,000.
- Wall-clock time is measured for performance analysis but never determines scientific stopping.
- A GitHub Actions timeout or VM shutdown is an interruption, not a completed trajectory.

Any scientific setting change requires a new protocol version and sequential experiment ID. Stopping override flags are forbidden for G-Set/SNAP protocol v7.

## Eight-VM execution

The protocol requires exactly eight workers. Graph registry position (j) is assigned to worker (j \bmod 8):

- G1 is position 0: worker index 0 (PCAG103A-13).
- G31 is position 30: worker index 6 (for example, PCAG103A-15).

Each worker completes a graph end-to-end: verify input, solve EVA once, execute the selected seeds and all six methods, independently verify, then publish. Only worker ID and worker index differ between machines.

All eight workers must use the same source commit, protocol, campaign identity, graph registry/selection, seeds, master seed, thread count, GPU/driver/compute capability, software package inventory and explicit Conda package lock. A mismatch is a hard failure; do not weaken fingerprint checks to admit a heterogeneous worker.

## PCAG103A-13 Windows environment

PCAG103A-13 is not an administrator. Preserve its existing user-owned Conda environment `hyperplane-sweep`.

- Locate Conda through `scripts/find-conda.bat`.
- Use `environment.pcag103a13.yml` and `scripts/prepare_pcag103a13_conda.ps1` to align the existing environment.
- Invoke every Python and project CLI command through `conda run --no-capture-output --prefix <existing-prefix>`.
- Do not use `actions/setup-python`, system Python, global pip, administrator privileges, `winget`, or system-wide changes.
- Use Windows PowerShell 5.1 (`shell: powershell`), not PowerShell Core.
- Set `NUMBA_NUM_THREADS=32`, `OPENBLAS_NUM_THREADS=1` and `CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1`.
- The NVIDIA driver is system-level and must already be installed. Conda supplies the CUDA runtime/toolkit libraries.
- Python 3.8+ on Windows does not search PATH for dependent DLLs of extension modules. The new `hyperplane_sweep.eva.windows_dll.configure_conda_dll_search()` registers the existing Conda `Library/bin` and related directories before Numba CUDA imports. The physical CUDA preflight must prove that this resolves the previous `_rt` DLL import failure.

Previously observed PCAG103A-13 hardware: NVIDIA RTX 4500 Ada Generation, driver 596.86, 24,570 MiB reported VRAM, and at least 32 logical CPUs available to the runner process. The Conda CUDA 13.2 runtime overlay installed successfully, but the earlier Numba CUDA import failed with Windows DLL error 126. No benchmark data was fetched and no scientific execution occurred in those attempts.

## Campaign identity and provenance

The shared campaign identity binds:

- exact source commit and source fingerprint;
- protocol bytes/hash and benchmark registry hash;
- graph selection and seed cohort;
- master seed, RNG/stream policy and method codes;
- EVA/rounding settings and stopping policy;
- stable hardware fingerprint;
- stable software/environment fingerprint and explicit Conda package-lock SHA-256;
- worker count, CPU thread count and publication target.

The stable environment fingerprint uses Python version rather than user-specific executable path. It includes installed distributions, pip-freeze hash, explicit Conda lock hash, project/protocol file hashes, runtime versions and source fingerprint.

Each graph bundle includes raw/canonical graph hashes, EVA factor hash/receipt, full EVA trace, all seed/method trajectories, initial/final packed partitions, CPU/wall timings, stop reasons, hardware/software provenance, pip lock, explicit Conda lock, independent verification receipt, artifact manifest and `COMPLETED.json`.

EVA factor arrays and active checkpoints remain worker-local. Completed graph bundles are immutable and are durable only after the publisher pushes to `main`, fetches the commit back, and verifies every artifact size and SHA-256. Git LFS is forbidden; the publisher uses ordinary Git blobs and checksummed chunking. Never force-push.

Normal shutdown resumes from local atomic checkpoints. If local storage is lost, already published graphs are skipped and unfinished graphs restart from EVA. Reassign an unfinished graph only after confirming its original worker has stopped.

## Workflows and validation

- Pull requests targeting `feature/biqmac-published-optimum-stopping` run CPU regression validation only. The physical PCAG103A-13 job is skipped on pull requests; it requires manual dispatch or the explicit `[run-gset-pilot]` commit token.
- `.github/workflows/gset-pcag103a13-pilot.yml` checks the PCAG103A-13 hostname as its first runner step, before Conda discovery or modification. Its selector includes the unique custom label `13`.
- The pilot workflow pins the exact push/manual commit SHA and writes an immutable source receipt with source commit/tree SHA, protocol checksum, explicit Conda lock hash, pip-freeze hash and hardware-inventory hash. It no longer attempts a remote tag push because the connected GitHub App does not have the required workflow-ref permission.
- The latest CPU validation on commit `7765b4ce8c55c9ac27ae17aca19f23c9863beedf` passed 80 tests and `compileall` (Actions run [52444247179](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52444247179)). This is software validation only, not eight-VM or scientific evidence.
- Pilot attempt [52443656348](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52443656348) ran on PCAG103A-13 and passed the hostname, 32-CPU and physical-CUDA checks. It stopped before EVA because the old workflow's remote source-tag push was rejected for missing workflow permission. No EVA solve, rounding trajectory or numerical result was produced; the hardware/Conda inventory artifact was uploaded. Commit `7765b4c` replaces that tag step with the immutable source receipt.
- Read-only runner preflight is orchestrated by `.github/workflows/gset-snap-vm-preflight.yml` using `configs/hardware/runner-targets.json`. Eight registered labels were provided by the owner: 13, 02, 08, 21, 22, 23, 15, 03 (worker indices 0–7 respectively). Registration does not prove environment readiness. The owner is installing Miniforge3 on the machines. The aggregate eight-worker gate requires all eight distinct hosts to pass on one source revision. No production campaign is authorized by the preflight. See `docs/VM_RUNNER_PREFLIGHT.md`.
- The existing BiqMac pilot workflow is not authorized for this campaign; do not use the `[run-biqmac-pilot]` token.

## Required pilot acceptance sequence

1. CPU regression suite and source compilation pass.
2. Existing PCAG103A-13 Conda environment is located and aligned without administrator access.
3. Physical CUDA initialization succeeds after registering Conda DLL directories.
4. Hardware/software inventory and explicit Conda lock are captured.
5. Dry-run confirms G1, seed 0, six methods, worker count 8 and worker index 0.
6. EVA solves G1 and meets all existing convergence criteria.
7. All six methods finish seed 0 and their final cuts independently verify.
8. The complete graph bundle is atomically committed to `main`.
9. The worker fetches the remote bundle and verifies every artifact checksum.
10. An independent replay re-solves EVA and replays all six rounding methods.

No scientific result is claimed until all ten steps pass.

## Simple graph-selection entry point

`program.py` accepts `-G1 -G2`, `--snap amazon dblp`, `--snap all`, `--list` and `--dry-run`. It uses the existing explicit-subset worker API with the full registry, fixed campaign IDs and stable graph-level worker IDs; it does not change protocol v7 or scientific parameters. The graph selection is independent of physical VM placement. The pilot now tests a real CUDA kernel before solving G1. Do not launch the definitive campaigns before the pilot and applicable production gates pass. The Windows install script uses the existing Conda-managed CUDA recipe; an exact shared lock is still required. PCAG103A-03 is a candidate for SNAP only, not an authorized full run yet.

## Current runner change (owner request)

PCAG103A-13 is excluded; the seven alternatives passed the main-branch physical CUDA kernel test (run 52468161551). The G1 seed-0 integration pilot now targets PCAG103A-02 on logical worker 0 via .github/workflows/gset-pcag103a02-pilot.yml, using the already-provisioned environment without re-solving dependencies. VM 03 remains the preferred SNAP candidate. The owner has now identified runners 18, 19 and 20. Main provisioning targets all ten eligible machines. The original eight logical partitions are unchanged; worker index 1 is temporarily unassigned in the strict static preflight map. The strict eight-host gate remains manual and is not yet satisfied. Do not launch the definitive campaigns until the applicable release gates pass. Historical PCAG103A-13 references above refer to earlier failed attempts only.

The VM 02 G1 integration pilot (52471699886) passed the physical CUDA kernel test but stopped before numerical execution because Git was missing. Main provisioning commit 05643db adds Conda-managed Git. The pilot now requires provisioned Git on PATH before actions/checkout and rejects REST/ZIP checkouts. Do not rerun the physical pilot until VM 02 passes updated provisioning. The eight-logical-worker scientific protocol remains frozen; the strict static release gate and ten-host graph scheduling still require validation.

## Windows EVA checkpoint repair

All ten active hosts passed Git and physical CUDA provisioning in run 52473304747. G1 pilot 52473550306 reached real CUDA EVA on VM 02, downloaded the pinned G1 input, and failed writing its first checkpoint with OSError [Errno 9] Bad file descriptor. The uploaded evidence (artifact 18124991358) contains factor-0.tmp.npy and no EVA completion receipt. No rounding trajectories or complete graph bundle were produced. The campaign manifest for G-Set experiment001 was already committed to main (d92618d); preserve it unchanged. Fix: reopen the flushed temporary factor in read/write mode before os.fsync on Windows; add a regression that rejects read-only descriptors and add full graph exception tracebacks to logs/receipts. Retry with experiment003 because experiment002 was already reserved for the definitive 31-seed G-Set campaign; never reuse the experiment001 identity after a source change. No numerical parameters change. Strict multi-host release gate is still pending.

## Ten-machine G-Set experiment

Owner explicitly requests one descriptive experiment, not separate numbered campaigns. See experiments/gset/README.md. Shared experiment004, G1–G10 assigned to ten distinct hosts. Each result uses experiments/gset/Gi/; runtime receipts under _provenance/ distinguish host-specific identities without misrepresenting environment homogeneity. Original production paths and gate remain unchanged. EVA GPU timing accumulator corrected. Seed 0 only for integration test; definitive 31-seed experiment002 unchanged. No BiqMac or VM 13.

## Current G-Set protocol v8 — owner-approved

The G1–G10 seed-0 integration completed on all ten VMs, including G4 recovery, run 52478228417. The new trial is experiment005: 31 paired seeds 0–30, patience 100, cap 1,000 native iterations, fixed-point early stop where implemented. EVA and numerical kernels unchanged. SNAP retains v7 stopping parameters (10 / 500000); no SNAP/BiqMac execution. Results publish to experiments/gset/iterations1000-patience100-seeds31/Gi/; previous experiment004 remains immutable. No full 71-graph run has been authorized in this step. Per-graph environment locks are retained; do not claim homogeneous cross-machine reproducibility until exact shared locks match. See the trial README.


## G-Set v9: extend the same graph result

Owner approved removing GW patience and preserving compact terminal state. GW now executes exactly its cumulative iteration ceiling (unless externally interrupted; no reference-optimum stop for G-Set). HS/CHS/PHS32/PHS96 retain iteration patience; KMeansNM retains fixed-point stopping as well as the iteration ceiling and patience. SNAP/BiqMac numerical stopping is unchanged. No numerical kernels, EVA rank, or seeds changed.

The current v8 graph directories under `experiments/gset/iterations1000-patience100-seeds31/Gi/` remain the canonical locations even after an extension; the folder name describes the initial budget only. Actual current budgets are in each graph's identity/receipt. One exact EVA factor is stored at `eva/factor.npy` for new G-Set bundles. The existing receipt.json contains the best hyperplane, PCG64 states, previous-improvement flag, and packed current labels for KMeansNM. The original trajectory.npz supplies the best partition, counters and history; no second trajectory copy is published.

On the original VM, in the existing user-owned Conda environment, use a clean checkout of the recorded v9 source commit (the initial v8-to-v9 migration uses the approved new v9 commit). Keep the original exact package lock, hardware and 32-thread settings:

```powershell
$env:NUMBA_NUM_THREADS="32"
$env:OPENBLAS_NUM_THREADS="1"
$env:CONDA_DLL_SEARCH_MODIFICATION_ENABLE="1"
$env:PYTHONDONTWRITEBYTECODE="1"
hyperplane-sweep extend-gset --graph G1 --max-iterations 10000 --patience 1000 --local-root "$env:LOCALAPPDATA/Hyperplane-Sweep/runs"
```

For the existing v8 results only, terminal states were not saved. Add `--reconstruct-legacy` once to authorize exact prefix replay. The original VM factor is reused if available (or supply `--factor-file`); otherwise EVA is recovered and must match the original SHA-256 exactly. Every reconstructed prefix must match original scientific observations and partition bytes. Original timings are retained; reconstruction overhead is recorded separately. To remove GW patience without increasing the current 1,000-iteration ceiling, use `--max-iterations 1000 --patience 100 --reconstruct-legacy` on the v8 result. No old jobs may still be running for that graph.

For v9 results, no prefix replay or EVA solve is needed. Extend only trajectories whose former stopping reason is superseded; converged partitions remain unchanged. Budgets cannot decrease. Increasing only the ceiling does not reopen non-GW patience-stopped trajectories if patience is unchanged. GW always uses the full ceiling. `--verify-only` computes and checks an extension without publishing it. Each verified extension replaces the existing graph bundle and its provenance receipt in one normal Git commit, guarded by compare-and-swap on the exact parent graph and receipt objects. Unrelated results remain untouched; Git retains previous generations. Never force-push or overwrite a different parent. Fresh v9 graph jobs use experiment006; the descriptive path is unchanged. Original in-flight v8 jobs are not altered. Do not mix partial v8/v9 graphs in inference; compare only after matching budgets and policies are verified. No automatic numerical launch is authorized by this implementation change.

## Validation and Windows I/O recovery

The initial implementation commit 6b41a8b0f9f53315a5e0fda7788cb0b19a548c50 passed 102 CPU tests in Actions run 52483136749 (36.63 s), including deterministic split-run equivalence for all six methods, GW cap-only stopping and legacy prefix reconstruction. Two older v8 jobs (G2 and G10, run 52480294913) stopped on WinError 5 during atomic replacement of resume.json. Adapt the bounded same-temp-file retry pattern from maxkcut/scripts/experiment025-windows-io-guard.py, without replacing the global os.replace or changing numerical operations. Add compare-and-swap publication regression with an unrelated intervening commit and rejection of stale parents. Failed extension staging is retained locally for inspection; an interrupted extension transaction is not yet automatically resumed from its staging directory. No physical v9 extension has been executed. Leave running/published v8 jobs untouched and do not dispatch a migration automatically.

## Owner-approved full benchmark campaign (experiment007, v10)

Execute all 71 G-Set and 15 SNAP/DIMACS10 graphs, 31 paired seeds, ten physical VMs. Common stopping: cap 1000, patience 100 except GW (no patience), KMeansNM fixed point. SNAP rank 100, G-Set prescribed rank. This supersedes the old eight-VM aggregate admission procedure only for experiment007, using a common exact stable hardware/software reference checked independently on every participating host; never admit mismatched runtimes. Retain older results, migrate completed v8 G-Set graphs in place, preserve failed evidence, no BiqMac or VM13. See docs/FULL_CAMPAIGN.md and the frozen assignment/reference files. Do not start another numerical cohort or merge without authorization.


## Shared campaign identity: exclude worker-local SNAP archive cache fields

The campaign manifest is shared by all workers, but each Windows VM imports only
its assigned SNAP archives. The local
`data/cache/snap_dimacs10/download_manifest.json` therefore contains different
`archive_sha256` entries on different VMs. Those values must not be included in
`selected_graphs` or the campaign identity. The canonical worker normalizer
`_stable_record` excludes `metadata.archive_sha256`, as it already excludes
worker-local raw and canonical graph hashes. Do not discard acquisition
provenance: retain archive and extracted-matrix SHA-256 values in each graph's
acquisition receipt and graph provenance. The regression test
`test_campaign_identity_ignores_worker_local_snap_archive_metadata` verifies
that different local cache states yield the same shared identity. Do not weaken
hardware, environment, protocol, source, registry, seed, or numerical-configuration
checks to resolve an identity mismatch.


## Windows EVA two-slot checkpoint mapping lifecycle

The experiment008 retry001 diagnostics from PCAG103A-23 (Actions run
53086751603, artifact 18381375627) exposed a Windows-specific resume defect.
The solver loaded the active EVA factor with `np.load(..., mmap_mode="r")`,
copied it into its writable working factor in chunks, but retained the mapping
for the rest of the solve. The two-slot checkpoint writer later rotated back
to that mapped factor path. Windows rejected the atomic replacement with
WinError 5. The failed EVA receipt then lacked `eva_summary.json`, so
independent graph verification correctly failed. This is a checkpoint
file-handle lifecycle defect, not a numerical convergence or CUDA defect.

The source-level repair is on branch
`fix/windows-checkpoint-mmap-close`: `restore_checkpoint` copies the
read-only mapping into the existing destination in bounded 4096-row blocks,
then explicitly closes the mapping in a `finally` block before returning
the saved state. The EVA solver uses this helper on resume. Regression tests
cover two-slot rotation, explicit mapping closure, and closure when the copy
fails. CPU CI run 53130421969 passed: 112 tests and `compileall`.

**Do not apply this new source commit directly to an in-flight experiment008
worker directory.** The package source fingerprint and campaign identity
include the source code, so a normal source update correctly rejects the
existing experiment008 checkpoints. The experiment008 recovery must retain
the original pinned source SHA e360d8b20aaaec28c767d9013f22ac23660f0e26
and use a separately versioned, checksum-recorded runtime compatibility shim
that closes the mapping immediately after the final restore chunk. The shim
must not change numerical arrays, seeds, stopping rules, EVA settings,
rounding implementations, or worker identity. Preserve the shim source and
SHA-256 in the recovery artifact. Future new campaigns should use the
source-level repair after it is reviewed and integrated.
