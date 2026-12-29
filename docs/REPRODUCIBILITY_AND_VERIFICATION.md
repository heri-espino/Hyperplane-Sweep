# Reproducibility and verification contract

## 1. Reproducibility is layered

The project distinguishes three claims:

1. **Protocol reproducibility:** the exact graph bytes, parser semantics, graph IDs, rank, factor precision, algorithms, seed IDs, RNG derivation, stopping policy and resource settings are frozen and recorded.
2. **Trajectory reproducibility:** under the same source, software environment, backend, inputs and seed identities, a run can be replayed to the recorded number of completed native iterations and its candidate/incumbent score and partition-hash traces compared.
3. **Cross-machine reproducibility:** the same protocol and seeds can be executed elsewhere, but floating-point details, CPU/GPU kernels, operating-system scheduling and time-based stopping may change exact trajectories or native iteration counts. Cross-machine equality is not promised; numerical agreement and scientific conclusions must be evaluated with stated tolerances.

The canonical seed IDs are exactly `0..30`. The master seed 2026 is a separate root for `SeedSequence`; it is not a replacement for those visible seed identifiers.

## 2. Immutable inputs and protocol identity

Before computation, record:

- source file URL/archive/member and original SHA-256 (G-Set also records pinned Git blob identity);
- parser name/version, symmetry/duplicate/self-loop/weight handling and canonical CSR SHA-256;
- graph name, stable IDs, `n`, `m`, signed/real/integer weight semantics;
- exact protocol file bytes and SHA-256;
- a frozen selected-dataset manifest, exact graph-registry copy/hash and exact benchmark reference-registry copy/hash;
- source fingerprint, Git commit, dirty state and project/dependency metadata;
- EVA rank, factor dtype, accumulation dtype, backend, storage mode and thread counts;
- all rounding method settings, time budgets, checkpoint intervals and resource-monitor interval.

No implicit fallback is permitted for rank, precision, storage or backend. A resource failure is recorded as a failure, not repaired by silently changing the experiment.

## 3. Randomness and pairing

Random streams use NumPy PCG64 initialized from a documented `SeedSequence` entropy tuple containing master seed, stable dataset ID, stable graph ID, factor-start ID, visible seed ID, stream ID and method code. Stable numeric stream/method codes are source-controlled. Python `hash()` is prohibited because it is process-randomized.

One initial normal and binary partition are generated per graph/seed and reused byte-for-byte by all six methods. Each method has its own proposal and fallback streams. The method execution order is saved but cannot affect stream values. The verifier regenerates each initial normal and checks initial normal/partition hashes and initial cut values.

## 4. EVA telemetry and stop evidence

Every full sweep stores the objective, objective-window change, maximum row angular movement, optional independent unit/stationarity audit, phase timings, sweep wall/CPU times and cumulative wall/CPU times. The EVA summary stores the exact convergence thresholds and final residuals.

`converged` is emitted only when all four numerical tests pass: objective-window change, maximum row movement, unit-norm feasibility and stationarity. `sweep_limit`, numerical error, interruption or missing final audit is not convergence. The verifier recomputes the final objective, unit-norm error and stationarity independently from the original graph and factor file.

The factor, two-slot checkpoint receipt and completed EVA trajectory are SHA-256 bound. EVA reports first-sweep wall/CPU time separately; lazy Numba/CUDA first-use is included in that first sweep and in the EVA active algorithm time. Checkpoints include the source/graph/rank/configuration/RNG identity. A resume with a different identity is rejected.

## 5. Rounding telemetry and stop evidence

Each completed native iteration stores:

- explicit iteration index (the legacy-readable `round` index is identical);
- current candidate cut and best incumbent cut;
- cumulative directions, Lloyd assignments, candidate intervals and invalid candidates;
- direct iteration wall time and process CPU time;
- cumulative active wall time and process CPU time;
- elapsed time and iteration count since the last incumbent improvement;
- process RSS and candidate/incumbent partition SHA-256 hashes.

Each method receipt stores first/last attempt timestamps, stop-detected and finish timestamps, stop reason, active algorithm wall and process CPU time, sums of direct iteration wall/CPU durations, JIT warm-up time, checkpoint I/O time, calendar elapsed time including resume downtime, time-to-best, best-found iteration, last improvement, stop thresholds/budget and overshoot. The final packed partition is retained and independently rescored.

**CPU time** is measured with `time.process_time_ns()`: process-wide CPU consumption, including all threads in the process (including the PHS candidate pool), excluding GPU execution and independent child processes. **Wall time** is measured with `time.perf_counter_ns()`. Direct per-iteration timers begin before candidate generation and end immediately after the native algorithm iteration. Cumulative active timers also include inter-iteration orchestration and telemetry gaps, but exclude JIT warm-up, checkpoint I/O and resume downtime. Thus, the sum of per-iteration durations can be lower than cumulative active time; the verifier checks the sum is bounded by the cumulative total, not equal to it.

EVA CUDA event time is stored separately as `gpu_device_ns` per sweep and cumulative GPU device time. It covers device work enqueued during EVA color updates; the full factor copy-to-host occurs after the event interval and remains included in EVA sweep wall time. CPU and GPU time can overlap and must not be added together. The campaign resource monitor additionally samples system-wide GPU utilization and VRAM; these samples are not per-process attribution.

G-Set and SNAP/DIMACS10 use a 1,000-second active wall-clock maximum per trajectory. GW, HS, CHS, PHS32 and PHS96 stop early only when both 10 consecutive non-improving native iterations and 60 seconds without improvement have elapsed. KMeansNM stops at a fixed point, subject to the same cap. BiqMac uses its pinned 178-row official published-optimum registry: each method/seed stops immediately when its incumbent reaches that graph's published target within the row's absolute tolerance, otherwise at 300 seconds; KMeansNM can also stop at a fixed point. A published target hit is recorded as published_optimum_reached, not as an independently audited certificate. Exceeding the target beyond tolerance is a hard reference/objective mismatch. G-Set and SNAP references are descriptive and never trigger early stopping. All policies are versioned in configs/protocol.yaml.

## 6. Independent verification

The standard verifier checks:

- frozen protocol checksum and current source fingerprint;
- event-log JSON structure, monotonic timestamps per process/attempt and final event-log checksum;
- artifact-manifest path safety, file existence, byte sizes and SHA-256 hashes;
- original graph input checksum and canonical graph identity;
- EVA factor checksum, shape, objective, unit norm and stationarity;
- EVA sweep trace lengths, objective monotonicity, cumulative timing and final summary consistency;
- all expected seed IDs, regenerated initial normals, paired partition hashes and initial cut scores;
- method-specific proposal/fallback RNG entropy identities;
- trajectory checksums, consecutive native iteration IDs, monotonic incumbents/counters/timestamps, direct iteration CPU/wall times, cumulative timing bounds, both stagnation thresholds and final incumbent partition hash;
- independent final cut score from the original graph and full graph/seed/method coverage.

Intermediate candidate partitions are not all stored because that would multiply graph-sized storage. Their hashes are stored. Optional deterministic replay regenerates candidate partitions and cuts for the recorded number of native iterations and compares hashes, scores, counters and final partition. Replay ignores wall-time fields because replay duration is naturally different.

Run all trajectories:

```bash
hyperplane-sweep verify --run-dir results/gset/experiment001 --replay
```

Or select an audit subset:

```bash
hyperplane-sweep verify --run-dir results/gset/experiment001 --replay-seeds 0,15,30
```

Full replay can cost as much as the original rounding campaign. It is an optional strong trajectory audit; ordinary verification remains required for every completed campaign.

## 7. Six-VM storage, durability and recovery

The six-VM execution model treats worker-local storage as temporary and GitHub as the durable source of truth. Each worker receives a deterministic round-robin shard of the same frozen graph selection. All six workers share one campaign ID, protocol identity, seed list, master seed, method set, worker count, thread/backend policy and publication branch. Only worker ID and worker index differ.

A worker runs one graph through EVA and all 31 paired seeds × six methods (186 trajectories by default). It does not publish partial graph output. After local independent verification passes, it creates a self-contained graph bundle and commits the entire directory atomically under `results/<benchmark>/<campaign-id>/graphs/<graph>/`. `COMPLETED.json` is the final marker in that commit. The publisher fetches the branch, checks for an existing immutable graph identity, commits only that graph path, pushes without force, retries non-fast-forward races by fetch/rebase, then fetches the published graph and verifies every SHA-256 entry. A failed push leaves the locally completed graph available for publication retry; it is not remotely complete until the commit and remote checksum verification succeed.

Published graph bundles include the graph source/canonical hashes and registry identity; protocol/source identity; EVA objective, convergence diagnostics, sweep trace, rank/backend and factor SHA-256; initial normals and packed paired partitions; every method's complete compressed iteration trace, receipts and final packed partition; hardware/software metadata; resource/timing observations; verification and artifact SHA-256 manifest. EVA factor arrays, working arrays and active checkpoints are deliberately excluded. A verifier can independently recompute all published cut values from the graph and packed partitions. To verify the full EVA-to-rounding pipeline, it must re-solve EVA using the published source/protocol and then replay the methods. Exact factor/trajectory hashes require the same source/backend/numerical hardware; cross-GPU objective/feasibility agreement is a separate numerical verification, not bitwise reproducibility.

Recovery semantics are explicit:

1. **Ordinary shutdown:** worker-local storage survives; atomic EVA and rounding checkpoints are resumed on the next invocation. A stale local lock is removed only when its recorded same-host process identity is proven dead or its PID has been reused.
2. **Complete VM storage reset:** local checkpoints/factors are lost. The worker fetches the GitHub campaign manifest and completion markers, skips every completed graph, and recomputes only unfinished graphs from EVA. Partial progress within the lost graph is not recoverable unless it was already checkpointed to persistent local storage.
3. **GitHub temporarily unavailable:** the graph remains complete locally but is not marked remotely complete. Re-running the worker retries publication without rerunning already-completed local trajectories.
4. **Worker permanently lost:** after confirming the original process is stopped, another VM can use `--reassign-graphs` for the unfinished subset while keeping the campaign-wide graph selection and campaign identity unchanged. The first successful graph commit is immutable; duplicate workers cannot overwrite it.

Git LFS is forbidden for `results/`. All published evidence is stored as ordinary Git blobs. The publisher splits oversized artifacts into checksummed 40 MiB chunks and rejects any residual blob above 90 MiB, below GitHub's 100 MiB hard blob limit. Result bundles include packed initial/final partitions and compressed traces; EVA factors and checkpoints remain local. Do not commit secrets. Use a fine-grained GitHub credential with repository Contents read/write permission through Git Credential Manager, `gh auth setup-git` or SSH. Direct pushes require an unprotected publication branch; use a shared results branch if `main` is protected.

## 8. Statistical integrity

The graph is the inferential unit. The 31 seeds are paired repeated starts within a graph, not 31 independent graph observations. Preserve per-seed raw results; compute graph-level summaries before cross-graph inference. Predeclare endpoints, method-pair family, missing-run treatment, confidence intervals and Holm adjustment. Do not infer on an incomplete or failed cohort, and do not mix development pilots with the primary cohort.

## 9. Limitations to state honestly

- A numerically converged EVA factor is not a global-optimality certificate.
- A best-known reference cut is not a certified optimum without an audited proof/certificate.
- Time-budgeted runs can complete different numbers of native iterations across machines or system loads.
- CUDA simulator tests do not establish physical-GPU parity, memory safety or speed.
- System-wide NVIDIA VRAM telemetry may include other processes.
- Replaying exact partition hashes is expected on the same source/environment/backend; cross-backend or cross-platform bitwise equality is not promised.


## Published reference targets

Reference registries preserve their source classification. G-Set values are reported feasible/best-known values; SNAP values are EVA-derived Table 3 baselines; neither is an early-stop target. The BiqMac CSV contains 178 published optimum values from the official 2007 library tables and is enabled as a per-method/per-seed stopping target.

A published target hit is not a certificate generated by this software. The verifier checks that the final incumbent equals the target within the pinned absolute tolerance, that the trajectory stopped on the first target hit, that no method/seed was stopped on behalf of another, and that a cut exceeding the target is treated as a reference/objective mismatch. Campaigns snapshot and SHA-256 pin the selected reference CSV.
