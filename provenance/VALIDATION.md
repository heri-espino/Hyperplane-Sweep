# Validation receipt — Hyperplane-Sweep 0.8.1.dev0 / protocol-v6

This source archive updates the execution protocol, CPU worker pool, stopping rules and timing telemetry. **The test suite was not executed during this packaging turn**, at the user's request. No previous-release test result is carried forward as v0.8.0 validation evidence.

## Required software validation

Run in the documented environment:

```powershell
$env:NUMBA_NUM_THREADS = "32"
$env:OPENBLAS_NUM_THREADS = "1"
python -m pytest -q
python -m compileall -q src tests scripts
python -m pip wheel . --no-deps --no-build-isolation -w wheelhouse
```

Retain the exact command, environment, test count, duration, wheel filename and SHA-256 here after execution.

## Required CPU parallelism validation

- Confirm the process can access 32 logical processors.
- Confirm `--threads 32` is accepted and smaller CPU affinity is rejected rather than silently capped.
- Confirm PHS32 uses 32 candidate workers for a 32-candidate iteration.
- Confirm PHS96 uses 32 candidate workers over three waves of 32 candidates.
- Confirm the persistent pool is reused across iterations.
- Compare single-worker and 32-worker candidate results on deterministic small weighted graphs.
- Verify process CPU-seconds increase with concurrent thread work and are not confused with wall seconds.

## Required timing validation

- Verify per-iteration wall and process CPU timers bracket candidate generation and the complete native iteration.
- Verify cumulative active wall/CPU totals include inter-iteration orchestration but exclude JIT warm-up, checkpoint I/O and resume downtime.
- Verify sums of direct iteration durations are bounded by cumulative totals, not forced to equal them.
- Verify CPU time includes all threads in the process and excludes GPU execution and independent child processes.
- Verify CUDA events record EVA device work per sweep; validate event timing on physical NVIDIA hardware.

## Physical GPU validation

Not performed in this packaging environment. Physical NVIDIA execution, CUDA event timing, driver compatibility, numerical parity, VRAM behavior, large-graph memory preflight, GPU utilization and performance remain release gates.

## Windows and distributed validation

Not performed for v0.8.0. Validate clean Windows 11 installation, 32-worker CPU affinity, six physical VMs publishing concurrently to GitHub, real authentication/branch protection, shutdown/reboot resume and complete VM-storage reset.

## Scientific campaigns

No definitive G-Set, SNAP/DIMACS10 or native BiqMac campaign is claimed by this source package. The 178 BiqMac values have been transcribed from the official 2007 library tables and are name/family/vertex-count checked by the registry loader; their correspondence to every parsed graph's standard cut objective and the early-stop path still require test validation and a one-instance pilot. Dataset/reference audits, representative resource preflights, physical-GPU validation and owner approval of the frozen campaign remain required.


## Published-optimum target stopping (protocol v6)

Implementation added but not executed in this source branch:
- BiqMac's 178 published values are loaded from the pinned CSV and matched against the official archive names, families and vertex counts.
- Each method/seed checks the initial incumbent and every completed iteration against the published target using the row's absolute tolerance.
- Only the matching method/seed stops on a hit; other methods and seeds continue.
- A target hit is recorded as published_optimum_reached, not as a mathematical certificate.
- A cut above the target beyond tolerance is a hard reference/objective mismatch.
- G-Set and SNAP references remain descriptive and are not stopping targets.

Required before campaign launch: run the new regression tests, run the BiqMac registry audit against the downloaded archive, manually verify a representative graph's cut convention and reference value, and complete one graph/one seed/one method smoke validation.


## PCAG103A-13 self-hosted Actions runner environment

The initial PCAG103A-13 pilot attempt (GitHub Actions run [52430543746](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52430543746)) failed in `actions/setup-python@v5`: Python 3.12 was absent from the runner tool cache and the action's temporary-directory installation failed. The job stopped before dependency installation, host/CUDA checks, benchmark fetch, or any scientific execution. No benchmark result or hardware validation is claimed from this attempt.

The second attempt (GitHub Actions run [52432046537](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52432046537)) reached PCAG103A-13 and checked out the repository, but failed at the Conda-discovery step because the runner does not have PowerShell Core (`pwsh`). The available shell is Windows PowerShell 5.1. The failure occurred before Conda discovery or environment inspection, so Conda availability remains unverified; no CUDA preflight, archive fetch or scientific execution occurred. The workflow now uses `shell: powershell` and writes GitHub environment variables as UTF-8 without a BOM for Windows PowerShell compatibility.

The third attempt (GitHub Actions run [52432483609](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52432483609)) passed Conda discovery, environment update, dependency verification, exact host verification and the 32-logical-CPU affinity check. CUDA initialization then failed because NVIDIA's CUDA Python pathfinder could not locate a CUDA runtime DLL (`cudart`). The error does not establish that the physical GPU or system driver is absent: the workflow did not yet capture `nvidia-smi` or the driver version. No BiqMac archive fetch, graph solve or scientific result occurred. Next, capture the installed driver/GPU and CUDA runtime search paths, then install compatible CUDA runtime libraries within the existing Conda environment if the system driver is present.

The correct Windows environment already exists in the repository configuration: `environment.yml` defines the Conda environment `hyperplane-sweep`; `scripts/find-conda.bat` locates the user-level Conda installation; and `install.bat` updates the environment. All self-hosted Windows Python and CLI invocations must run through that existing environment using `conda run`. The corrected pilot workflow fails closed if the environment is unavailable to the runner account. On this feature branch it requires the explicit `[run-biqmac-pilot]` commit-message marker; `workflow_dispatch` becomes available after the workflow is present on the default branch.

CPU validation remains separate: GitHub-hosted Ubuntu run [52430543978](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52430543978) passed all 62 tests and source compilation. This does not establish physical CUDA or Windows-runner validation.
