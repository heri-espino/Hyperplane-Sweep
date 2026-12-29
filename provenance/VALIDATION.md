# Validation receipt — Hyperplane-Sweep 0.8.0 / protocol-v5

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

No definitive G-Set, SNAP/DIMACS10 or native BiqMac campaign is claimed by this source package. Dataset/reference audits, representative resource preflights, physical-GPU validation and owner approval of the frozen campaign remain required.


## Eight-VM G-Set/SNAP campaign preparation

The eight-VM workflow is added on branch `feature/eight-vm-gset-snap-campaign`. It is intentionally gated: ordinary pushes do not start a runner job; `[preflight-gset-snap-8vm]` starts preflight only and `[run-gset-snap-8vm]` starts a bounded campaign batch only after the eight-host preflight passes. The workflow-dispatch default is also preflight. BiqMac is excluded from this campaign. Physical validation on all eight registered VMs has not yet been performed; do not treat the workflow definition or CPU CI as evidence that all eight hosts are ready.


The preflight mapping is deterministic by case-insensitive hostname order rather than GitHub matrix scheduling order. This keeps each physical VM's worker index stable between bounded workflow invocations and preserves worker-local checkpoint paths when GitHub schedules jobs differently on a later run.


For bounded multi-run campaigns, the workflow creates an annotated preflight tag named `hyperplane-sweep-<campaign-id>-gset-snap-preflight`. Its canonical JSON message freezes the source commit, base/results branches, stable hostname-to-worker-index map and Conda/Python/CUDA software-stack fingerprint. Later batch runs verify this tag before launching workers; a changed host pool or environment requires a new campaign ID.
