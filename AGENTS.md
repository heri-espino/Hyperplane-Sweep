# Agent instructions

## Repository-first workflow

Before changing anything, inspect `README.md`, `AGENTS.md`, `HANDOFF.md`, all files under `docs/`, `configs/protocol.yaml`, the relevant source modules and tests. Preserve the current scientific protocol unless the owner explicitly approves a new protocol. Keep the repository tree clean: do not add archived protocols, old package inventories, superseded validation reports, abandoned experiments or compatibility entry points.

## Canonical scientific protocol

- `configs/protocol.yaml` is the only active protocol. Canonical rounding seed IDs are exactly `0,1,2,...,30`; master seed 2026 is a separate PCG64 root.
- One EVA factor is solved per graph and shared by GW, KMeansNM, HS, CHS, PHS32 and PHS96.
- G-Set and native BiqMac use `min(n, ceil(sqrt(2*(n+1))))`; SNAP/DIMACS10 uses exactly rank 100. Never silently change rank or precision.
- All six methods share each seed's initial normal and partition. Proposal/fallback RNG streams are method-specific and keyed by stable integer codes; do not use Python `hash()`.
- G-Set/SNAP use the protocol's equal active wall-clock budget per trajectory. BiqMac uses ten elapsed-time stagnation windows plus a safety cap. Do not compare method-specific round counts as equal compute.
- EVA convergence requires the objective-window, maximum angular update, unit-norm and stationarity criteria in the README/protocol. A sweep limit is not convergence.

## Mandatory production GPU policy

- Every production `run` and `worker` execution requires a physical NVIDIA CUDA device and a successful per-graph VRAM preflight before EVA starts.
- There is no automatic backend selection, CPU EVA fallback, rank reduction, precision reduction or storage-mode substitution. If CUDA is missing, the simulator is active, driver initialization fails or VRAM is insufficient, abort with a clear error before the graph run starts.
- Production EVA backend is CUDA only. The CPU implementation remains available for isolated unit tests and low-level development only; the CLI does not expose a CPU production mode.
- CPU is used for parallel rounding, graph loading, objective/score auditing, statistics and independent verification. Do not claim concurrent CPU/GPU EVA updates.
- The experimental hybrid EVA implementation is not part of this repository's production architecture and must not be reintroduced without explicit review and physical validation.

## Windows self-hosted runner environment

- All Windows self-hosted runner jobs must use the existing user-owned Conda environment named `hyperplane-sweep`, defined by `environment.yml`.
- Locate Conda with `scripts/find-conda.bat` and verify that the named environment exists for the same Windows account under which the Actions runner service is running. Use Windows PowerShell 5.1 (`shell: powershell`), not PowerShell Core, on the current PCAG103A-13 runner.
- Invoke every Python and project CLI command through `conda run --no-capture-output --prefix <existing-environment-prefix>`. Do not use `actions/setup-python`, system Python, system-wide pip, global package installs, `winget`, or administrative changes on a self-hosted Windows runner. GitHub-hosted Linux validation jobs may use `actions/setup-python`.
- If the existing environment needs alignment, use `conda env update --prefix <existing-environment-prefix> --file environment.yml`; set `CONDA_ALWAYS_YES=true` rather than relying on Conda CLI versions that may not accept `--yes` for `env update`. This updates only the user-owned environment. If Conda or the environment is unavailable, fail closed and ask the owner to provision it with `install.bat` under the runner account.
- Set `NUMBA_NUM_THREADS=32`, `OPENBLAS_NUM_THREADS=1`, and `CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1` before Python starts. Verify at least 32 logical CPUs are available to the runner process; otherwise abort rather than silently changing the protocol thread count.

## Eight-VM execution and durable results

- The current distributed campaign scope is G-Set and SNAP/DIMACS10 only. BiqMac remains outside this campaign; do not schedule it unless the owner explicitly reopens that scope.
- Use `hyperplane-sweep worker` for distributed campaigns. Commit and tag the exact source/protocol first; workers require a clean Git working tree and bind the exact source commit into campaign identity.
- All eight VMs must use the same source commit, campaign ID, benchmark/graph selection, seed IDs, master seed, thread count, CUDA policy, publication repository and branch. Only worker ID and worker index differ.
- The preflight sorts the eight unique host names case-insensitively and freezes a stable host-to-worker-index map (0..7) for the campaign. Each worker then receives its deterministic registry-order round-robin shard. This host-derived mapping must remain stable across reruns so local checkpoints remain resumable. A graph is completed on one worker from EVA through all six methods. The G-Set and SNAP shards are run sequentially by the same VM job so each benchmark uses the same eight-worker pool.
- The eight-VM preflight must confirm eight distinct runner names and host names, physical CUDA, at least 32 available logical CPUs, 32 Numba threads, synchronized Windows time, identical Python dependency fingerprints, and exact non-overlapping coverage of both graph registries before any scientific execution. Before the first solve, an immutable annotated preflight tag must pin the source SHA, base/results branches, sorted host-to-worker map and Conda/Python/CUDA fingerprint. Every later batch must match that tag; changing the VM pool or environment requires a new sequential campaign ID.
- GitHub is the durable source of truth for completed graphs. Each complete, independently verified graph is published in one atomic ordinary-Git commit under `results/<benchmark>/<campaign-id>/graphs/<graph>/`.
- A graph is durable only after `COMPLETED.json` and the artifact SHA-256 manifest have been fetched back and verified. Never mark a local-only result as durable.
- Put worker-local checkpoints under the user's persistent `%LOCALAPPDATA%\Hyperplane-Sweep\runs` directory, outside the GitHub Actions checkout. Ordinary shutdown resumes from those checkpoints. A full local-storage reset skips graphs already committed to GitHub and recomputes only unfinished graphs from EVA.
- Reassign unfinished graphs only after the original worker is confirmed stopped. Completed graph paths are immutable; never overwrite them.
- Git LFS is forbidden for results. Use ordinary Git blobs and the publisher's chunking policy. Never force-push. Keep credentials outside the repository.
- EVA factor arrays and active checkpoints remain worker-local. Publish factor hashes/diagnostics, initial/final packed partitions, full iteration histories, receipts, hardware/software metadata, verification and artifact checksums.

## Execution and provenance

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
