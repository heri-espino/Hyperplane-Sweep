# Algorithm reference

This document expands the algorithm descriptions in the root README and is intended to be read alongside the implementation.

## EVA: multicolor coordinate ascent

For a weighted undirected graph and factor rows `y_i` constrained to the unit sphere, the factor objective is

\[
F(Y)=\frac12\sum_{(i,j)\in E}w_{ij}(1-y_i^\top y_j).
\]

Holding all rows other than `y_i` fixed, define `h_i = sum_j w_ij y_j`. The maximizing coordinate on the unit sphere is `y_i = -h_i / ||h_i||`; a numerically zero field leaves the row unchanged. The code initializes rows by normalizing independent Gaussian vectors.

A deterministic greedy graph coloring creates independent sets. Color sets are processed in order, and rows in one set are independent and may be updated concurrently. The CPU reference kernel uses Numba `prange` for low-level test/development comparisons. The factor is stored as float32; local-field and objective accumulation are float64.

### Convergence test

Defaults: at least 50 sweeps, at most 10,000 sweeps, a 20-sweep objective window, relative objective tolerance `1e-5`, maximum row movement `1e-3` radians, unit error `1e-6`, and stationarity angle `1e-3` radians.

\[
\Delta_t=\frac{F_t-F_{t-20}}{\max(1,|F_{t-20}|)}.
\]

After the minimum sweep count, candidate convergence requires `-1e-7 <= Delta_t <= 1e-5` and maximum row angular movement at most `1e-3`. The independent audit must additionally verify `max_i | ||y_i|| - 1 | <= 1e-6` and maximum stationarity angle
\[
\max_{i:\lVert h_i\rVert_2>10^{-15}}\arccos\!\left(\operatorname{clip}\left(\frac{-y_i^\top h_i}{\lVert y_i\rVert_2\lVert h_i\rVert_2},-1,1\right)\right)\le10^{-3}
\]
between `y_i` and `-h_i`. A relative objective decrease larger than `1e-7` per sweep (scaled by `max(1, |F|)`) raises an arithmetic error. All criteria are conjunctive. Reaching the sweep cap yields `sweep_limit`; rounding is not run. This is local numerical convergence, not a global-optimality certificate.

### Accelerator implementation and production policy

Production EVA is **CUDA-only**. Before any production `run` or `worker` command fetches benchmark data or creates experiment output, the program requires a physical NVIDIA GPU, a working driver/runtime and a non-simulator CUDA context. Before each graph's EVA solve, a second preflight estimates factor, CSR graph and workspace allocations and requires the configured VRAM safety reserve. Missing CUDA, simulator-only execution, initialization failure or insufficient VRAM is a hard error. There is no automatic backend selection, CPU fallback, rank reduction, precision reduction or storage substitution.

The CUDA implementation in `src/hyperplane_sweep/eva/cuda_backend.py` uses one CUDA block per vertex row and threads across embedding coordinates. A local-field kernel is followed by a block reduction/normalization kernel. The factor and CSR graph remain device-resident across sweeps; a rank-aware bounded workspace chunks large color classes. Physical-GPU numerical parity, memory behavior and performance remain release gates; simulator tests validate kernel logic only.

The CPU implementation in `src/hyperplane_sweep/eva/cpu_backend.py` remains available for isolated low-level unit tests and development, but the production CLI never selects it for EVA. CPU parallelism is used for the six rounding methods, graph loading, objective/score auditing and independent verification. No hybrid EVA backend is part of the repository.

## Rounding methods

Each graph has one EVA factor. Each start creates a deterministic unit normal and its induced binary partition; all six methods share that exact initialization. Proposal and fallback RNG streams are separate.

### GW

Sample a fresh Gaussian normal `z`, normalize it to `r`, and cut by the sign of `y_i dot r`. Score each partition on the original graph and retain the best.

### KMeansNM

Use the current two-way labels to compute and normalize the two factor-vector cluster sums. Reassign each vertex by the sign of its dot product with the difference of the two centers. A degenerate center uses a seeded factor row. Stop when the labels no longer change. The best cut incumbent is retained separately from the current labels.

### HS

Sample a random tangent direction at the current unit normal. Parameterize the great-circle arc by `r(alpha)=cos(alpha) r + sin(alpha) v`. Compute all vertex zero-crossing events, group equal angles, update the cut incrementally between events, and select the best open interval. Reconstruct a midpoint normal and independently verify its labels and cut before accepting it.

### CHS

Use the HS event sweep, but when the preceding round improved, construct the tangent direction from the difference between normalized cluster centroids. Project it into the tangent plane at the current normal. If the centroid direction is degenerate or there was no preceding improvement, use a random tangent direction.

### PHS32 and PHS96

Generate respectively 32 or 96 random tangent directions and evaluate all corresponding HS arcs against the same incumbent in one batch. Do not update the incumbent midway through a batch. After the batch completes, accept the best strict improvement. Candidate evaluations use a bounded thread pool; the 96-candidate method does not materialize all candidate partitions at once.

## Native iteration semantics, CPU parallelism and stopping

One **native iteration** is method-specific:

| Method | One iteration | Candidate concurrency |
|---|---|---|
| GW | One random hyperplane evaluation | One candidate |
| KMeansNM | One complete Lloyd assignment/update | One Lloyd update |
| HS | One complete hyperplane-arc sweep | One candidate |
| CHS | One complete centroid-guided hyperplane-arc sweep | One candidate |
| PHS32 | One complete batch of 32 candidates | Up to 32 CPU workers |
| PHS96 | One complete batch of 96 candidates | 32 CPU workers, three waves |

The canonical CPU worker count is 32 logical processors. `--threads 32` is the default and must be identical on all six campaign VMs. The runner checks process CPU affinity and the configured Numba thread maximum; it refuses to silently cap the requested count. PHS32/PHS96 use a persistent 32-worker `ThreadPoolExecutor`; each candidate calls the Numba `nogil` arc kernel. PHS96 does not launch 96 OS threads: it schedules 96 candidates in three waves across 32 workers. HS/CHS/GW have one candidate per iteration and do not create 32 independent candidate tasks. BLAS is constrained to one thread to avoid nested oversubscription.

The primary convergence plot uses incumbent cut quality versus native iteration. Candidate directions, intervals and other work counters remain secondary diagnostics. Iteration counts are not equal-work units across methods: one PHS96 iteration evaluates 96 candidates while one HS iteration evaluates one. Therefore, also report incumbent quality versus CPU-seconds and wall-clock seconds.

Stopping policies in the sole active protocol:

- **G-Set and SNAP/DIMACS10:** 1,000-second active wall-clock cap. For GW, HS, CHS, PHS32 and PHS96, stop early only when both (i) no improvement for 10 consecutive native iterations and (ii) no improvement for 60 elapsed seconds are satisfied. The conjunction is checked at completed-iteration boundaries. KMeansNM stops at a fixed point (unchanged labels), subject to the same 1,000-second cap. An audited certified optimum may stop any method immediately.
- **Native BiqMac:** 300-second active wall-clock cap, or immediate termination upon reaching an explicitly audited certified optimum. KMeansNM also stops at its fixed point. A best-known feasible reference is not a certificate and does not trigger early termination.

All methods accept a new incumbent only when the cut improves by more than `1e-8`; ties preserve the prior incumbent. The best partition is retained independently of the current candidate state and is rescored on the original graph at termination. The exact stop reason, elapsed stagnation, iteration count, wall-cap overshoot and best-found iteration/time are saved in the receipt.

## Timing semantics

- **CPU-seconds:** measured with `time.process_time_ns()`. This is process-wide CPU consumption and includes all threads in the process, including the PHS candidate pool. It excludes GPU execution and does not include independent child processes.
- **Wall-clock seconds:** measured with `time.perf_counter_ns()`.
- **Per-iteration CPU/wall time:** direct deltas measured around candidate generation and the complete native iteration.
- **Cumulative CPU/wall time:** active elapsed totals include inter-iteration orchestration and telemetry gaps, but exclude JIT warm-up, checkpoint I/O and resume downtime.
- **EVA GPU time:** CUDA events measure device work enqueued during EVA color updates. This is separate from CPU and wall time; CPU/GPU durations are not additive.

The sum of per-iteration durations can be lower than cumulative algorithm time because inter-iteration orchestration is included only in the cumulative clock. Verification checks the per-iteration sums against cumulative upper bounds, not equality. The receipt records both measurements and explicit unit/clock semantics.

## Implementation map

- EVA solver and sweep loop: `src/hyperplane_sweep/eva/solver.py`
- Deterministic graph coloring: `src/hyperplane_sweep/eva/coloring.py`
- CPU update: `src/hyperplane_sweep/eva/cpu_backend.py`
- CUDA color-class-parallel backend: `src/hyperplane_sweep/eva/cuda_backend.py`
- Convergence audit: `src/hyperplane_sweep/eva/convergence.py`
- GW: `src/hyperplane_sweep/rounding/goemans_williamson.py`
- KMeansNM: `src/hyperplane_sweep/rounding/spherical_kmeans.py`
- HS event sweep: `src/hyperplane_sweep/rounding/hyperplane_sweep/arc_search.py`
- CHS direction: `src/hyperplane_sweep/rounding/hyperplane_sweep/centroid_directions.py`
- PHS batches: `src/hyperplane_sweep/rounding/hyperplane_sweep/parallel_directions.py`
- Shared runner and stopping: `src/hyperplane_sweep/rounding/runner.py`, `src/hyperplane_sweep/rounding/stopping.py`
