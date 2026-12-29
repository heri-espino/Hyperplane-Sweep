# Handoff — Hyperplane-Sweep 0.8.1.dev0

**Active protocol:** `configs/protocol.yaml` (`hyperplane-sweep-protocol-v6`)

## Canonical scientific design

- Rounding seed IDs are exactly `0..30` (31 paired starts); master seed 2026 is a separate PCG64 `SeedSequence` root.
- One EVA factor per graph is shared by GW, KMeansNM, HS, CHS, PHS32 and PHS96.
- G-Set and native BiqMac use `min(n, ceil(sqrt(2*(n+1))))`; SNAP/DIMACS10 uses exactly rank 100.
- EVA uses float32 factor storage and float64 local-field/objective accumulation. Production EVA requires physical CUDA; no CPU fallback exists.
- G-Set/SNAP: 1,000-second active wall-clock maximum; non-KMeans methods stop only after both 10 non-improving native iterations and 60 seconds without improvement. KMeansNM stops at a fixed point.
- BiqMac: 178 published optimum targets are loaded from the official library registry. Each method/seed stops immediately when its own incumbent reaches its published target within 1e-6; otherwise it stops at 300 active wall-clock seconds. A hit is recorded as published_optimum_reached, not as an independently audited certificate. KMeansNM retains its fixed-point stop. A target exceedance beyond tolerance is a hard reference/objective mismatch.
- Iteration semantics are method-native: GW one sampled hyperplane; KMeansNM one Lloyd update; HS/CHS one complete arc sweep; PHS32 one batch of 32; PHS96 one batch of 96.

## CUDA EVA and CPU rounding

- Production EVA requires a physical NVIDIA CUDA device. There is no `auto` backend, CPU fallback, hybrid EVA, rank reduction or precision reduction.
- CUDA event timing is recorded per EVA sweep for device work during color updates. EVA wall time, process CPU time and CUDA event time are distinct and must not be added together.
- Rounding is CPU-based. The canonical worker count is 32 logical processors, set with `--threads 32` and `NUMBA_NUM_THREADS=32` before Python starts.
- PHS32 uses a persistent 32-worker `ThreadPoolExecutor` for 32 independent candidate arcs. PHS96 uses the same 32 workers in three waves of 32 candidates. The Numba arc kernel releases the GIL.
- CPU-seconds use process-wide `time.process_time_ns()` and include threads in this process. Wall seconds use `time.perf_counter_ns()`. Direct per-iteration timings are recorded separately from cumulative active totals, which include inter-iteration orchestration.

## Six-VM execution

All six VMs check out the same clean, tagged source commit. Only worker ID and worker index differ. Every worker must use the same `--threads 32`, campaign identity, benchmark, graph selection, seeds, master seed, stopping policy and source commit.

Example VM 01:

```powershell
$env:NUMBA_NUM_THREADS = "32"
hyperplane-sweep worker --benchmark gset --campaign-id experiment001 `
  --graphs all --worker-id PCAG103A-13 --worker-index 0 `
  --worker-count 6 --max-graphs 3 --threads 32 --fetch-missing
```

Repeat the same command after an ordinary shutdown. Local checkpoints resume the active graph. After complete local-storage loss, the worker skips graph bundles already committed to GitHub and recomputes unfinished graphs from EVA.

## Publication contract

Each verified complete graph is one immutable atomic Git commit under `results/<benchmark>/<campaign-id>/graphs/<graph>/`. GitHub is the durable source of truth. A graph is complete only after its commit has been fetched back and every artifact checksum has been verified. Git LFS is forbidden; ordinary Git blobs and the publisher's checksummed chunking policy are used. Never force-push or overwrite a completed graph. EVA factor arrays and active checkpoints remain local; the published factor hash/receipt permits an independent verifier to re-solve EVA.

## Validation status and release gates

The CPU regression suite passed on GitHub-hosted Ubuntu in Actions run [52430543978](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52430543978): 62 tests passed and `python -m compileall -q src` passed. This is software/CPU validation only; it does not close any physical-GPU, Windows-runner, or scientific release gate.

The first PCAG103A-13 pilot attempt, Actions run [52430543746](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52430543746), failed in `actions/setup-python@v5` while trying to download Python 3.12 into the runner's temporary directory. No Conda environment was activated, no dependencies were installed, no CUDA preflight or benchmark-data fetch was reached, and no scientific experiment started. This attempt is invalid as hardware or experimental evidence.

The PCAG103A-13 workflow is being corrected to use the existing non-administrator Conda environment `hyperplane-sweep` from `environment.yml`, discovered through `scripts/find-conda.bat`. Every Python and CLI invocation on that self-hosted Windows runner must use `conda run`; the workflow must not invoke `actions/setup-python` or system-level pip there. The pilot is manual-dispatch only so a workflow-file commit cannot launch it unexpectedly.

No definitive full benchmark campaign or journal result is claimed by this source package.


## Reference registries

- G-Set: data/benchmarks/references/gset-reference-values.csv (71 descriptive reported feasible/best-known values; no early stop).
- SNAP: data/benchmarks/references/snap-eva-table3-reference.csv (15 EVA Table 3 baselines; adaptive remains unresolved; no early stop).
- BiqMac: data/benchmarks/references/biqmac-reference-values.csv (178 published optimum targets from Tables 6–10; per-method/per-seed early stop).
- Each campaign snapshots its selected reference CSV and records SHA-256. The verifier checks the snapshot, row mapping, stop reason and target hit.


## PCAG103A-13 Conda environment

The Windows self-hosted runner is not an administrator. Use the existing user-level Conda environment `hyperplane-sweep`. The base environment is defined by `environment.yml`; PCAG103A-13 adds the machine-compatible CUDA stack through `environment.pcag103a13.yml` and `scripts/prepare_pcag103a13_conda.ps1`. The workflow locates Conda through `scripts/find-conda.bat`, verifies that the environment already exists for the runner service account, updates that same prefix, and invokes every Python/project command through `conda run --no-capture-output --prefix <existing-prefix>`.

Do not use `actions/setup-python`, system Python, global pip, administrator privileges, or install a second Python distribution on PCAG103A-13. The current runner provides Windows PowerShell 5.1 but not PowerShell Core, so use `shell: powershell` rather than `shell: pwsh`. The workflow fails closed if the Conda installation or environment is not visible to the runner account. CUDA runtime/toolkit libraries may be installed inside Conda, but the NVIDIA driver is system-level and cannot be installed by Conda. The workflow therefore checks the driver separately before CUDA initialization. It also requires 32 available logical CPUs and sets `NUMBA_NUM_THREADS=32` and `OPENBLAS_NUM_THREADS=1` before Python starts.

## PCAG103A-13 BiqMac pilot

The dedicated workflow is `.github/workflows/biqmac-pcag103a13-pilot.yml`. On this feature branch, a push starts the pilot only when the commit message explicitly contains `[run-biqmac-pilot]`; ordinary workflow edits skip both jobs. GitHub only exposes `workflow_dispatch` after the workflow exists on the repository's default branch (`main`), so that is not currently available from this feature branch. The pilot first runs the CPU regression suite on GitHub-hosted Ubuntu, then targets a self-hosted Windows X64 runner and checks that its machine name is exactly PCAG103A-13 before any benchmark execution.

The pilot is intentionally restricted to `g05_60.0`, seed 0, and all six methods. It fetches/audits the BiqMac archive, checks the complete 178-row reference mapping, refreshes and commits `provenance/SHA256SUMS`, checks the worker dry-run, and then executes one graph-level worker shard. The worker publishes the independently verified bundle to this feature branch under `results/biqmac/experiment001/graphs/`. It uses the 300-second per-method/seed cap and published-optimum stopping; no full campaign is launched.

Latest diagnostic attempt [52433273464](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52433273464) identified the hardware as an NVIDIA RTX 4500 Ada Generation with driver 596.86 and 24,570 MiB of reported GPU memory. The exact PCAG103A-13 host, existing Conda environment and 32-logical-CPU affinity all passed. The driver is present, but `CUDA_PATH` is unset, no system CUDA Toolkit directory was found, and the Conda environment had no discoverable `cudart` DLL. No archive fetch or scientific execution occurred.

The first attempt to apply the CUDA 13.2 Conda overlay ([52434000162](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52434000162)) reached the setup script. It found no stale PyPI-managed CUDA distributions to remove, then stopped because this Conda version does not support `--yes` on `conda env update`. The environment update therefore did not run, and no CUDA runtime was installed. The script now uses Conda's `CONDA_ALWAYS_YES` environment setting and omits that unsupported option.

The next attempt ([52434374428](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52434374428)) successfully installed the CUDA 13.2 Conda overlay and found `cudart64_13.dll` under the environment's `Library/bin`. The CUDA Python extension `_rt` still failed to load with Windows error 126 ("The specified module could not be found"). The likely issue is Windows DLL dependency search for Conda's `Library/bin`, not absence of the runtime file. The workflow and `install.bat` now set `CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1` and explicitly probe the Conda DLL directory before CUDA preflight. No archive fetch or scientific execution occurred.

After a successful pilot, inspect its run log, remote campaign status, published graph bundle and each method receipt. Confirm that target hits are labelled `published_optimum_reached`, never `certified_optimum`, and that only the matching method/seed stops. Do not expand to all 178 graphs or 31 seeds until this pilot and the physical CUDA checks pass.
