# Agent instructions

## Repository-first workflow

Before changing anything, inspect `README.md`, `AGENTS.md`, `HANDOFF.md`, all files under `docs/`, `configs/protocol.yaml`, the relevant source modules and tests. Preserve the current scientific protocol unless the owner explicitly approves a new protocol. The active development branch uses protocol v9. Do not back-port it to main without approval. Keep the repository tree clean: do not add archived protocols, old package inventories, superseded validation reports, abandoned experiments or compatibility entry points.

## Canonical scientific protocol

- `configs/protocol.yaml` is the only active protocol. Canonical rounding seed IDs are exactly `0,1,2,...,30`; master seed 2026 is a separate PCG64 root.
- One EVA factor is solved per graph and shared by GW, KMeansNM, HS, CHS, PHS32 and PHS96.
- G-Set and native BiqMac use `min(n, ceil(sqrt(2*(n+1))))`; SNAP/DIMACS10 uses exactly rank 100. Never silently change rank or precision.
- All six methods share each seed's initial normal and partition. Proposal/fallback RNG streams are method-specific and keyed by stable integer codes; do not use Python `hash()`.
- G-Set protocol v8 uses iteration-only stopping: 100 consecutive non-improving native iterations or 1,000 native iterations maximum, with early fixed-point stopping for KMeansNM. SNAP retains 10 and 500,000. Wall time is measured but never determines scientific stopping. BiqMac retains its separate 178-entry published-optimum/300-second policy and is excluded from the current G-Set/SNAP campaign.
- EVA convergence requires the objective-window, maximum angular update, unit-norm and stationarity criteria in the README/protocol. A sweep limit is not convergence.

## Mandatory production GPU policy

- Every production `run` and `worker` execution requires a physical NVIDIA CUDA device and a successful per-graph VRAM preflight before EVA starts.
- There is no automatic backend selection, CPU EVA fallback, rank reduction, precision reduction or storage-mode substitution. If CUDA is missing, the simulator is active, driver initialization fails or VRAM is insufficient, abort with a clear error before the graph run starts.
- Production EVA backend is CUDA only. The CPU implementation remains available for isolated unit tests and low-level development only; the CLI does not expose a CPU production mode.
- CPU is used for parallel rounding, graph loading, objective/score auditing, statistics and independent verification. Do not claim concurrent CPU/GPU EVA updates.
- The experimental hybrid EVA implementation is not part of this repository's production architecture and must not be reintroduced without explicit review and physical validation.

## Windows self-hosted runner environment

- All Windows self-hosted runner jobs, including PCAG103A-13, must use the existing user-owned Conda environment named `hyperplane-sweep`, defined by `environment.yml`.
- Locate Conda with `scripts/find-conda.bat` and verify that the named environment exists for the same Windows account under which the Actions runner service is running. The current PCAG103A-13 runner provides Windows PowerShell 5.1 but not PowerShell Core; use GitHub Actions `shell: powershell`, not `shell: pwsh`.
- Invoke every Python and project CLI command through `conda run --no-capture-output --prefix <existing-environment-prefix>`. Do not use `actions/setup-python`, system Python, system-wide pip, global package installs, `winget`, or administrative changes on a self-hosted Windows runner. GitHub-hosted Linux validation jobs may use `actions/setup-python`.
- If the existing environment needs alignment, use `conda env update --prefix <existing-environment-prefix> --file environment.yml`; this updates only that user-owned environment. PCAG103A-13 additionally uses `environment.pcag103a13.yml` and `scripts/prepare_pcag103a13_conda.ps1` to install Conda-managed `numba-cuda=0.30.4` and `cuda-version=13.2` in the same existing environment. CUDA runtime/toolkit libraries may be installed inside that environment, but the NVIDIA display/compute driver is system-level and cannot be installed by Conda. Verify the driver before attempting CUDA initialization. If Conda or the environment is unavailable, fail closed and ask the owner to provision it with `install.bat` under the runner account. Never install Conda, replace the NVIDIA driver, or create a replacement environment from the workflow.
- Set `NUMBA_NUM_THREADS=32`, `OPENBLAS_NUM_THREADS=1`, and `CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1` before Python starts on Windows Conda runners. Verify at least 32 logical CPUs are available to the runner process; otherwise abort rather than silently changing the protocol thread count.

## Eight-VM execution and durable results

- Use `hyperplane-sweep worker` for distributed campaigns. Commit the exact source/protocol and pin the same immutable commit SHA on every VM; a remote Git tag is not required. The pilot source receipt records source commit/tree SHA and protocol, Conda, pip and hardware checksums. Workers require a clean Git working tree and bind the exact source commit into campaign identity.
- All eight VMs must use the same source commit, campaign ID, benchmark/graph selection, seed IDs, master seed, thread count, CUDA policy, hardware fingerprint, software/Conda lock, publication repository and branch. Only worker ID and worker index differ.
- Default assignment is deterministic registry-order round robin over eight workers. A graph is completed on one worker from EVA through all six methods.
- GitHub is the durable source of truth for completed graphs. Each complete, independently verified graph is published in one atomic ordinary-Git commit under `results/<benchmark>/<campaign-id>/graphs/<graph>/`.
- A graph is durable only after `COMPLETED.json` and the artifact SHA-256 manifest have been fetched back and verified. Never mark a local-only result as durable.
- Ordinary shutdown resumes from worker-local checkpoints. A full local-storage reset skips graphs already committed to GitHub and recomputes only unfinished graphs from EVA. Do not claim recovery of unpublished partial work after its only local checkpoint has been erased.
- Reassign unfinished graphs only after the original worker is confirmed stopped. Completed graph paths are immutable; never overwrite them.
- Git LFS is forbidden for results. Use ordinary Git blobs and the publisher's chunking policy. Never force-push. Keep credentials outside the repository.
- EVA factor arrays and active checkpoints remain worker-local. Publish factor hashes/diagnostics, initial/final packed partitions, full iteration histories, receipts, hardware/software metadata, verification and artifact checksums.

## Execution and provenance

- Shared campaign identity must contain cohort-wide immutable inputs, not worker-local cache state. For SNAP, exclude `metadata.archive_sha256` from `_stable_record`/`selected_graphs`: each VM imports only its assigned archives, so local download-manifest values differ. Keep archive and extracted-matrix SHA-256 values in per-graph acquisition receipts and graph provenance. Preserve stable registry fields and the common dataset-registry checksum. Regression-test campaign identity across different worker-local cache manifests.
- Preserve raw inputs or durable source URLs, raw/canonical graph hashes, protocol/source/environment hashes, factor hashes, seed/RNG identities, full EVA and rounding traces, receipts, hardware/environment metadata, event logs, failures and artifact manifests.
- Record per-sweep/per-round candidate/incumbent values, counters, wall/CPU times, stagnation, time-to-best, stop reason and overshoot. Do not report only final cuts.
- Distinguish active algorithm time, JIT warm-up, checkpoint I/O and calendar elapsed including resume downtime.
- Do not run large campaigns without explicit owner authorization and resource preflight.
- Do not overwrite results. Use sequential `experiment001`, `experiment002`, ... campaign IDs.

## Development hygiene

- Keep EVA and rounding implementations independently testable; campaign orchestration belongs in `execution/`.
- Add tests for every behavioral change, especially mandatory CUDA failure, seed 0, deterministic streams, pairing, replay, resume, checksum mismatch, concurrent Git pushes, immutable publication, VM reset behavior and stopping policies.
- Update README, HANDOFF, protocol, algorithm, schema, reproduction, verification and release-gate docs as appropriate.
- Create numbered experiment records only for actual approved experiments. Do not store package-development history in `experiments/` or `results/`.
- Run the complete test suite and record the exact command, environment and result. Do not invent validation results.
- Respect existing branches, PRs and concurrent agents. Never merge without authorization. Commit/push only when explicitly requested and access is available.


## Deterministic G-Set/SNAP protocol v7

- Exactly eight workers are required. Worker count is part of the protocol and campaign identity.
- The shared campaign identity includes stable hardware and software fingerprints. All eight VMs must match CPU/GPU identity, GPU driver/compute capability, Python/package inventory and explicit Conda package lock. A mismatch is a hard failure.
- Windows CUDA imports must register the active Conda DLL directories with `configure_conda_dll_search()` before importing Numba CUDA. Preserve the existing user-owned Conda environment and invoke every Python/CLI command through `conda run`.
- See `docs/DETERMINISM_CONTRACT.md` for the full scientific and operational contract.


## Eight-VM preflight gate

- Before any multi-VM numerical campaign, complete the read-only preflight documented in `docs/VM_RUNNER_PREFLIGHT.md`.
- Use one unique custom GitHub Actions runner label per VM and an explicit label-to-worker-index mapping. Do not rely on generic Windows labels for a definitive worker assignment.
- Require eight distinct machine names and runner names, matching stable hardware/software fingerprints, the existing `hyperplane-sweep` Conda environment and explicit package lock, physical CUDA, synchronized Windows time, and 32 available/configured Numba workers.
- Verify both G-Set and SNAP dry-run shards against the frozen registry-order `j % 8` assignment. A failed preflight must not start EVA or rounding.
- The preflight must not install/update packages, require administrator access, fetch benchmark graphs, write experiment results or modify the publication branch.

## Approved integration experiment layout

Owner authorized one shared experiment004 for ten G-Set host integration checks, descriptive paths experiments/gset/G1 through G10, per-graph runtime receipt in experiments/gset/_provenance. These are individual graph tasks of one diagnostic experiment, not a shared homogeneous production cohort. Keep strict per-host source/clock/lock/CUDA/CPU/verification checks and original production worker identity. Do not relax production release gate or overwrite completed bundles. See experiments/gset/README.md.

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

## Owner-approved full benchmark campaign (experiment007, v10)

Execute all 71 G-Set and 15 SNAP/DIMACS10 graphs, 31 paired seeds, ten physical VMs. Common stopping: cap 1000, patience 100 except GW (no patience), KMeansNM fixed point. SNAP rank 100, G-Set prescribed rank. This supersedes the old eight-VM aggregate admission procedure only for experiment007, using a common exact stable hardware/software reference checked independently on every participating host; never admit mismatched runtimes. Retain older results, migrate completed v8 G-Set graphs in place, preserve failed evidence, no BiqMac or VM13. See docs/FULL_CAMPAIGN.md and the frozen assignment/reference files. Do not start another numerical cohort or merge without authorization.
