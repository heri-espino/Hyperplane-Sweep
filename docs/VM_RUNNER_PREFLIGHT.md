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

Supply the mapping as a JSON array containing exactly eight objects:

    [
      {"worker_index": 0, "runner_label": "LABEL_FOR_PCAG103A_13", "expected_machine_id": "PCAG103A-13"},
      {"worker_index": 1, "runner_label": "LABEL_FOR_VM_02", "expected_machine_id": "VM-HOST-02"},
      {"worker_index": 2, "runner_label": "LABEL_FOR_VM_03", "expected_machine_id": "VM-HOST-03"},
      {"worker_index": 3, "runner_label": "LABEL_FOR_VM_04", "expected_machine_id": "VM-HOST-04"},
      {"worker_index": 4, "runner_label": "LABEL_FOR_VM_05", "expected_machine_id": "VM-HOST-05"},
      {"worker_index": 5, "runner_label": "LABEL_FOR_VM_06", "expected_machine_id": "VM-HOST-06"},
      {"worker_index": 6, "runner_label": "LABEL_FOR_PCAG103A_15", "expected_machine_id": "PCAG103A-15"},
      {"worker_index": 7, "runner_label": "LABEL_FOR_VM_08", "expected_machine_id": "VM-HOST-08"}
    ]

The machine names above are illustrative except for the two known examples. Replace every placeholder with the actual label and hostname. Worker index 0 is the PCAG103A-13 G1 shard; worker index 6 is the shard containing G31 under the current G-Set registry order. The remaining six mappings must be explicitly assigned before dispatch.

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
