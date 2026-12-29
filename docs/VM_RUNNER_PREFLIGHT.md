# Eight-VM runner preflight

## Purpose

The eight-VM preflight is an infrastructure gate, not a numerical experiment. It verifies that eight distinct Windows self-hosted GitHub Actions runners can execute the frozen G-Set/SNAP protocol with the required physical NVIDIA CUDA environment.

The preflight is read-only with respect to the scientific environment and result repository. It does not:

- install, update, remove or recreate Conda packages;
- require administrator privileges;
- download benchmark graphs;
- solve EVA or run a rounding method;
- publish graph results or modify the main branch;
- change the protocol, worker count, seed list, rank, precision or stopping rule.

## Frozen execution contract

- Protocol: hyperplane-sweep-protocol-v7.
- Workers: exactly eight, with explicit worker indices 0..7.
- Assignment: registry-order round robin, j % 8 == worker_index.
- Seeds: IDs 0..30, master seed 2026, PCG64 streams.
- Methods: GW, KMeansNM, HS, CHS, PHS32 and PHS96.
- Rounding: 32 logical CPU workers; NUMBA_NUM_THREADS=32; OPENBLAS_NUM_THREADS=1.
- EVA: physical NVIDIA CUDA only; no CPU fallback or CUDA simulator.
- Publication target for the subsequent campaign: main.
- Each worker owns complete graphs. A graph is never split between workers.

The expected shard sizes are:

| Benchmark | Graphs | Per-worker graph counts (indices 0 through 7) |
|---|---:|---|
| G-Set | 71 | 9, 9, 9, 9, 9, 9, 9, 8 |
| SNAP/DIMACS10 | 15 | 2, 2, 2, 2, 2, 2, 2, 1 |

Each graph has 31 seeds and six methods, hence 186 rounding trajectories after its one EVA solve.

## Explicit label-to-worker mapping

Every VM must have a unique custom GitHub Actions runner label. The workflow uses that label in the runner selection, rather than allowing an arbitrary Windows runner to receive the job.

The owner-provided labels are stored in [runner-targets.json](../configs/hardware/runner-targets.json). The current mapping is:

| Worker index | Expected machine | Custom label |
|---:|---|---|
| 0 | PCAG103A-02 | 02 |
| 1 | Unassigned | — |
| 2 | PCAG103A-08 | 08 |
| 3 | PCAG103A-21 | 21 |
| 4 | PCAG103A-22 | 22 |
| 5 | PCAG103A-23 | 23 |
| 6 | PCAG103A-15 | 15 |
| 7 | PCAG103A-03 | 03 |

The workflow `.github/workflows/gset-snap-vm-preflight.yml` schedules only the registered targets on the exact custom labels. It validates the hostname and runner name before checkout, uses a separate checkout directory, invokes the existing Conda environment without installing or updating anything, and uploads one receipt per host. The aggregate gate requires eight valid receipts. VM 13 is excluded by owner request; worker 1 is temporarily unassigned. The seven remaining hosts passed the main-branch standalone physical CUDA test. The workflow is manual until the new runner labels are confirmed and the static target map is completed. A smoke test alone is not the full release gate. G1 belongs to worker 0; G31 belongs to worker 6. No graph is solved by this workflow.

Do not reuse a custom label. A label attached to more than one runner is not a unique machine selector. The aggregate validator independently checks that all eight jobs returned eight distinct machine names and eight distinct runner names.

## Per-VM checks

Each runner captures:

1. GitHub runner name, selected custom label and Windows hostname.
2. Exact source commit SHA and clean working-tree status.
3. Existing hyperplane-sweep Conda prefix and Python interpreter prefix.
4. CPU affinity and active/maximum Numba thread capacity.
5. NUMBA_NUM_THREADS=32, OPENBLAS_NUM_THREADS=1 and Windows Conda DLL search configuration.
6. Physical CUDA initialization, device name, compute capability, free/total VRAM and nvidia-smi driver inventory.
7. Windows Time service synchronization status and source.
8. Complete installed Python distribution inventory, pip-freeze hash and explicit Conda package-lock hash.
9. Stable hardware and software fingerprints using the same functions as the campaign identity.
10. Dry-run G-Set and SNAP worker plans for the assigned index, without fetching graphs or creating experiment output.

The aggregate gate requires identical hardware and software fingerprints across all eight VMs. It also verifies the exact source SHA, protocol-derived worker count, full 31-seed/six-method design, CUDA-only backend, publication branch and registry-order graph shards.

## Failure policy

Any missing runner, duplicate label, duplicate host, duplicate runner name, source mismatch, dirty checkout, missing Conda lock, CUDA failure, unsynchronized clock, insufficient CPU/Numba capacity, fingerprint mismatch or shard mismatch fails the gate.

A failed preflight does not start a graph. Fix the underlying infrastructure or environment issue and rerun the preflight. Never weaken the protocol or silently change the worker count to make a runner pass.

## Result retention

Each VM emits a JSON receipt containing its hardware/software inventories, fingerprints, CUDA evidence, environment lock hash and dry-run plans. The aggregate report records the eight label-to-host-to-worker mappings and expected G-Set/SNAP shards. Retain these artifacts with the campaign's source commit and protocol snapshot.

The preflight artifact is evidence of infrastructure readiness only. It is not evidence that EVA converges, that numerical results are reproducible, or that a graph result has been atomically published and independently verified.
