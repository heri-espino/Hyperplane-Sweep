# Experimental protocol — version 6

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
- Native BiqMac Max-Cut:

- The official Biq Mac Library reference registry contains 178 published optimum values, mapped by exact archive filename to Tables 6–10 of the 2007 library.
- Maximum active wall-clock time: 300 seconds per method/seed.
- After initialization and after every completed native iteration, compare the incumbent cut with that graph's published optimum using the row-specific absolute tolerance (default 1e-6).
- If the target is reached, stop only that method/seed trajectory immediately, save its receipt and final partition, and continue with the next seed/method. A GW hit must not stop HS, CHS, KMeansNM, PHS32 or PHS96.
- If the target is not reached, stop at 300 seconds. KMeansNM may stop earlier at a fixed point.
- Record the stop reason as published_optimum_reached. This is a hit on a published benchmark target, not an independently generated mathematical certificate.
- If the computed cut exceeds the published value by more than tolerance, fail the trajectory as a graph/reference/objective-convention mismatch. Do not silently treat an exceeded target as a successful hit.

G-Set and SNAP/DIMACS10 reference files remain descriptive comparison baselines. They do not trigger early stopping: G-Set entries are reported feasible/best-known references (including conditional rows), while SNAP Table 3 values are EVA-derived baselines rather than Max-Cut optima.

All policies are checked at completed iteration boundaries. The last completed iteration may cause a small time-cap overshoot; it is recorded rather than hidden. The incumbent changes only when a cut improves by more than `1e-8`.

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
