# Experimental protocol — version 7

`configs/protocol.yaml` is the sole active protocol in this package. The canonical rounding seed IDs are exactly **0, 1, ..., 30**. The default cohort contains all 31 IDs. The master seed (`2026`) is a separate root for deterministic stream derivation; it does not change the visible seed IDs.

## 1. Campaign design

For each selected graph, the runner:

1. Loads the original source file and validates its raw checksum, parser metadata, graph dimensions and canonical weighted CSR representation; loads and SHA-256 pins the benchmark-specific reference registry.
2. Captures hardware, software, thread-pool, storage and Git/source provenance before computation.
3. Solves exactly one EVA factor using the benchmark-specific rank and explicitly selected backend.
4. Requires the complete EVA convergence test and independent factor audit to pass before rounding begins.
5. Generates one paired initial hyperplane normal and binary partition for each seed ID in `0..30`.
6. Runs GW, KMeansNM, HS, CHS, PHS32 and PHS96 from that exact same initial partition for each seed.
7. Saves per-sweep and per-iteration numeric trajectories, stop receipts, partition files, event records and resource telemetry.
8. Independently verifies graph identity, factor feasibility/objective, seed reconstruction, paired initialization, final cuts, trace invariants, checksums and coverage.
9. Creates an artifact inventory with byte sizes and SHA-256 hashes. Derived reports are rebuilt from verified raw receipts.

One EVA factor is shared across all six methods and all 31 rounding seeds for a graph. The factor initialization is a separate deterministic stream from rounding seeds.

## 2. Seed and random-stream policy

The default seed IDs are the explicit sequence:

```text
0, 1, 2, 3, ..., 30
```

`--seeds N` selects the first `N` IDs beginning at zero. `--seed-ids 0,10,30` selects an explicit subset and overrides `--seeds`.

PCG64 streams are derived using NumPy `SeedSequence` with the integer tuple:

```text
(master_seed, dataset_id, graph_id, factor_start, seed_id, stream_id, method_code)
```

Stable stream IDs are defined in `src/hyperplane_sweep/random_streams.py`. Method codes are fixed in source and recorded in each receipt. The shared initialization stream uses the shared method code; proposal and fallback streams are method-specific. The method execution order is deterministically permuted per seed and saved in `seed.json`; it does not determine any method's random numbers.

All six methods for a graph/seed receive the same normalized initial normal and binary partition. Proposal and fallback streams are distinct for each method. The verifier regenerates the initial normal and checks the stream entropy recorded in the seed and method receipts.

## 3. Rank policy

- G-Set: `min(n, ceil(sqrt(2*(n+1))))`.
- Native BiqMac Max-Cut: `min(n, ceil(sqrt(2*(n+1))))`.
- SNAP/DIMACS10: exactly `p=100`.

An infeasible rank or insufficient resource profile is a recorded error. The runner must never silently lower rank, change factor precision, switch backend or change storage mode.

## 4. EVA solver and convergence

EVA is deterministic multicolor coordinate ascent on unit-row vector factors. It maximizes

\[
F(Y)=\frac12\sum_{(i,j)\in E}w_{ij}(1-y_i^\top y_j),\qquad \|y_i\|_2=1.
\]

For each vertex, the weighted local field is `h_i = sum_j w_ij y_j`, and the coordinate maximizer is `y_i <- -h_i / ||h_i||` when the field norm exceeds `1e-15`; otherwise the row is retained. A deterministic greedy coloring partitions vertices into independent sets. Color classes are processed sequentially; vertices within a class are updated in parallel.

Active defaults: float32 factor storage; float64 local-field/objective accumulation; minimum 50 sweeps; maximum 10,000 sweeps; objective window 20 sweeps; relative objective tolerance `1e-5`; maximum row movement `1e-3` radians; unit norm error `1e-6`; stationarity angle `1e-3` radians; independent audit every 20 sweeps and whenever the candidate convergence test is reached.

After the minimum sweep count, candidate convergence requires all of:

\[
-10^{-7}\le\frac{F_t-F_{t-20}}{\max(1,|F_{t-20}|)}\le10^{-5},
\qquad \max_i\angle(y_i^{t-1},y_i^t)\le10^{-3}.
\]

The independent audit must additionally establish:

\[
\max_i|\|y_i\|_2-1|\le10^{-6},\qquad
\max_{i:\|h_i\|>10^{-15}}\angle(y_i,-h_i)\le10^{-3}.
\]

All conditions are conjunctive. A sweep limit, numerical error or interrupted solve is not convergence and must not launch rounding. This is numerical stationarity of the implemented factorized nonconvex problem, not a global SDP or Max-Cut certificate.

Production EVA requires a physical NVIDIA CUDA GPU. CUDA uses color-class-parallel kernels (one block per vertex row, threads over rank coordinates). Missing CUDA, simulator-only execution, driver failure or insufficient VRAM is a hard error. There is no CPU fallback, automatic backend selection, hybrid production backend, rank reduction or precision reduction. The CPU implementation is retained only for isolated low-level tests/development; production CPU work is used for rounding, graph loading, scoring and verification. Physical-GPU numerical parity, memory behavior and performance remain release gates.

## 5. Rounding iterations, CPU parallelism and stopping policies

The six methods are GW, KMeansNM, HS, CHS, PHS32 and PHS96. One native iteration is:

| Method | Iteration definition |
|---|---|
| GW | One random hyperplane and partition evaluation |
| KMeansNM | One complete Lloyd assignment/update |
| HS | One complete hyperplane-arc sweep |
| CHS | One complete centroid-guided hyperplane-arc sweep |
| PHS32 | One complete batch of 32 candidates |
| PHS96 | One complete batch of 96 candidates |

The primary convergence variable is native iteration count. Candidate directions, intervals, assignments and invalid reconstructions remain secondary work counters. Iteration counts are not equal-work units across methods; therefore quality-versus-iteration curves must be accompanied by quality-versus-CPU-seconds and quality-versus-wall-seconds curves.

The canonical CPU worker count is 32 logical processors. All eight VMs must use the same `--threads 32` setting unless a new protocol is approved. PHS32/PHS96 use a persistent 32-worker `ThreadPoolExecutor` over independent candidate arcs. The Numba arc kernel releases the GIL. PHS32 evaluates 32 candidates with up to 32 concurrent workers; PHS96 evaluates 96 candidates in three bounded waves of 32. This is CPU candidate parallelism, not GPU rounding. CUDA is used for EVA only. BLAS threads are limited to one to avoid nested oversubscription.

G-Set and SNAP/DIMACS10 (protocol v7):

- GW, HS, CHS, PHS32 and PHS96 stop after **10 consecutive native iterations without an incumbent improvement**.
- KMeansNM stops when labels are unchanged (fixed point).
- The fixed ceiling is **500,000 native iterations** per method/seed.
- Wall-clock time is recorded for performance analysis but never determines scientific stopping.
- A GitHub Actions timeout, process interruption or VM shutdown is an interruption, not a completed trajectory.

The non-KMeans stopping condition is:

\[
r-r_{\mathrm{last\ improvement}}\geq 10.
\]

This iteration-only rule removes machine speed and elapsed-time scheduling from the scientific stopping decision.

Native BiqMac Max-Cut (retained separately; excluded from the current G-Set/SNAP campaign):

- The official Biq Mac Library reference registry contains 178 published optimum values, mapped by exact archive filename to Tables 6–10 of the 2007 library.
- Maximum active wall-clock time: 300 seconds per method/seed.
- After initialization and after every completed native iteration, compare the incumbent cut with that graph's published optimum using the row-specific absolute tolerance (default 1e-6).
- If the target is reached, stop only that method/seed trajectory immediately, save its receipt and final partition, and continue with the next seed/method. A GW hit must not stop HS, CHS, KMeansNM, PHS32 or PHS96.
- If the target is not reached, stop at 300 seconds. KMeansNM may stop earlier at a fixed point.
- Record the stop reason as published_optimum_reached. This is a hit on a published benchmark target, not an independently generated mathematical certificate.
- If the computed cut exceeds the published value by more than tolerance, fail the trajectory as a graph/reference/objective-convention mismatch. Do not silently treat an exceeded target as a successful hit.

G-Set/SNAP iteration-patience decisions are checked at completed native-iteration boundaries and are independent of elapsed time. The separate BiqMac time-cap policy records any last-iteration overshoot. The incumbent changes only when a cut improves by more than `1e-8`.

## 6. Timing semantics and telemetry

For every rounding iteration, the trace stores the native iteration index, candidate/incumbent cuts, direct per-iteration wall/CPU nanoseconds, cumulative active wall/CPU nanoseconds, improvement flag, stagnation iteration/time counters, work counters, RSS and candidate/incumbent partition hashes.

- `time.process_time_ns()` measures **process-wide CPU-seconds**. It includes the 32 PHS worker threads because they execute in the same process. It excludes GPU execution and independent child processes.
- `time.perf_counter_ns()` measures monotonic elapsed wall-clock time.
- Per-iteration durations are measured directly around candidate generation and the complete native iteration.
- Cumulative active totals also include inter-iteration orchestration/telemetry gaps; JIT warm-up, checkpoint I/O and resume downtime are recorded separately.
- EVA GPU time is measured separately with CUDA events around device work in color updates. CPU, wall and GPU time can overlap and must not be added together.

Therefore, sums of direct per-iteration durations can be lower than cumulative active totals. The verifier checks that iteration sums do not exceed cumulative totals and verifies their receipt checksums/values; it does not require equality.

The method receipt records the stopping policy, iteration count, CPU/wall totals, sums of iteration durations, best-found iteration/time, last improvement, stagnation values, stop reason, budget and overshoot. EVA per-sweep traces additionally store CUDA-event GPU time and cumulative GPU device time. The campaign resource monitor records system-wide NVIDIA GPU utilization and VRAM samples; these are not per-process attribution.

## 7. Completion and failure semantics

A method is complete only when its trajectory and receipt exist and all identity/checksum checks pass. A graph is complete only when EVA converged and all requested seed/method combinations are complete. A campaign is complete only when every requested graph passes verification. Missing, failed, capped, interrupted or nonconverged work remains explicit; no result is silently dropped.

A resume requires the exact run directory and matching protocol, source, graph, factor, seed list, configuration, environment and hardware identity. Checkpoints store algorithm state and RNG states. Resume downtime is reported separately from active compute time.

## 8. References and inference

Reference values retain their source classification. G-Set values are descriptive reported feasible/best-known values; SNAP values are EVA-derived Table 3 baselines; neither is a stopping target. BiqMac published optimum values are per-method/seed stopping targets, but a hit is recorded as published_optimum_reached and never described as an independently audited certificate. The graph is the statistical unit; repeated seeds are paired within graph and are not independent graph observations. Inferential analysis requires a complete, verified cohort and a predeclared endpoint/family, including Holm adjustment where specified.
