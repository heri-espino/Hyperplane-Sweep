# Handoff — Hyperplane-Sweep 0.8.0

**Active protocol:** `configs/protocol.yaml` (`hyperplane-sweep-protocol-v6`)

## Canonical scientific design

- Rounding seed IDs are exactly `0..30` (31 paired starts); master seed 2026 is a separate PCG64 `SeedSequence` root.
- One EVA factor per graph is shared by GW, KMeansNM, HS, CHS, PHS32 and PHS96.
- G-Set and native BiqMac use `min(n, ceil(sqrt(2*(n+1))))`; SNAP/DIMACS10 uses exactly rank 100.
- EVA uses float32 factor storage and float64 local-field/objective accumulation. Production EVA requires physical CUDA; no CPU fallback exists.
- G-Set/SNAP: 1,000-second active wall-clock maximum; non-KMeans methods stop only after both 10 non-improving native iterations and 60 seconds without improvement. KMeansNM stops at a fixed point.
- BiqMac: 300-second active wall-clock maximum, or earlier when an audited certified optimum is reached. KMeansNM stops at a fixed point. There is no stagnation-based early stop for the other BiqMac methods.
- Iteration semantics are method-native: GW one sampled hyperplane; KMeansNM one Lloyd update; HS/CHS one complete arc sweep; PHS32 one batch of 32; PHS96 one batch of 96.

## CUDA EVA and CPU rounding

- Production EVA requires a physical NVIDIA CUDA device. There is no `auto` backend, CPU fallback, hybrid EVA, rank reduction or precision reduction.
- CUDA event timing is recorded per EVA sweep for device work during color updates. EVA wall time, process CPU time and CUDA event time are distinct and must not be added together.
- Rounding is CPU-based. The canonical worker count is 32 logical processors, set with `--threads 32` and `NUMBA_NUM_THREADS=32` before Python starts.
- PHS32 uses a persistent 32-worker `ThreadPoolExecutor` for 32 independent candidate arcs. PHS96 uses the same 32 workers in three waves of 32 candidates. The Numba arc kernel releases the GIL.
- CPU-seconds use process-wide `time.process_time_ns()` and include threads in this process. Wall seconds use `time.perf_counter_ns()`. Direct per-iteration timings are recorded separately from cumulative active totals, which include inter-iteration orchestration.

## Eight-VM execution: G-Set and SNAP only

The current campaign workflow is `.github/workflows/gset-snap-eight-vm.yml`. It schedules eight distinct self-hosted Windows X64 VMs, validates their Conda environments and physical CUDA devices, checks exact graph sharding, and then runs G-Set followed by SNAP/DIMACS10 on each VM. BiqMac is intentionally excluded from this campaign.

All eight VMs check out the same clean, tagged source commit. The preflight sorts their unique host names case-insensitively and freezes a stable host-to-worker-index mapping `0..7`; registry-order round robin then assigns each graph to exactly one VM. The host-to-index mapping remains the same across batch reruns, preserving each VM's local checkpoint identity. The default campaign uses seed IDs `0..30`, master seed 2026, all six rounding methods, and 32 CPU workers for candidate batches.

The workflow defaults to **preflight only**. It can be started by pushing a commit containing `[preflight-gset-snap-8vm]` or `[run-gset-snap-8vm]` to the campaign branch. After the workflow is on the repository's default branch, `workflow_dispatch` offers `preflight` and `run` modes. A full run is gated on successful eight-host preflight and creates an immutable source tag plus a preflight tag containing the host-to-worker mapping and Conda/Python/CUDA fingerprint. Every subsequent batch must match that tag; changing the VM pool or software environment requires a new campaign ID.

Example VM 01 manual command (repeat on each VM with a unique worker ID and index):

```powershell
$env:NUMBA_NUM_THREADS = "32"
$env:OPENBLAS_NUM_THREADS = "1"
$env:CONDA_DLL_SEARCH_MODIFICATION_ENABLE = "1"
conda run --no-capture-output --name hyperplane-sweep hyperplane-sweep worker --benchmark gset --campaign-id experiment001 `
  --graphs all --worker-id VM01 --worker-index 0 `
  --worker-count 8 --threads 32 --fetch-missing
```

Use the same command for `snap_dimacs10`, changing only the benchmark. The workflow processes a bounded batch per VM and can be rerun with the same campaign ID to continue. It uses `%LOCALAPPDATA%\Hyperplane-Sweep\runs` for persistent worker-local checkpoints, outside the checkout so later Actions checkouts cannot delete them.

The two benchmarks use separate campaign directories (`results/gset/experiment001` and `results/snap_dimacs10/experiment001`) and share one results branch, `results/experiment001-gset-snap`, based on the exact source branch. Re-running the same source/campaign skips remotely completed graph bundles and resumes local checkpoints. A changed source or protocol requires a new sequential campaign ID.

## Publication contract

Each verified complete graph is one immutable atomic Git commit under `results/<benchmark>/<campaign-id>/graphs/<graph>/`. GitHub is the durable source of truth. A graph is complete only after its commit has been fetched back and every artifact checksum has been verified. Git LFS is forbidden; ordinary Git blobs and the publisher's checksummed chunking policy are used. Never force-push or overwrite a completed graph. EVA factor arrays and active checkpoints remain local; the published factor hash/receipt permits an independent verifier to re-solve EVA.

## Validation status and release gates

This source package contains the v0.8.0 code and updated protocol. The test suite and physical GPU workflows were not executed during this packaging turn. No previous-release validation claim is carried forward as v0.8.0 evidence. Before definitive campaigns, complete code/test validation, physical NVIDIA CUDA event/kernel validation, 32-worker CPU concurrency/timing validation, Windows clean installation, six-VM GitHub concurrency/authentication test, VM shutdown/reset test, full dataset/reference audit and independent end-to-end verification. See `docs/RELEASE_GATES.md`.

No definitive full benchmark campaign or journal result is claimed by this source package.
