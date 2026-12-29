# Experiment artifact schema — protocol v4 and distributed graph bundles

A distributed campaign is stored under `results/<benchmark>/experimentNNN/`. Its root contains a shared `campaign.json`; each completed graph is a separate atomic Git commit under `graphs/`. Worker-local run directories additionally contain EVA factors and active checkpoints, but those are deliberately excluded from the published bundle.

Published layout:

```text
results/<benchmark>/experimentNNN/
  campaign.json
  graphs/
    gNNN-graph-name/
      COMPLETED.json
      artifact_manifest.json
      graph.json
      identity.json
      backend_selection.json
      factor_reference.json       # hash/shape/dtype only; no factor path or array
      eva_summary.json
      eva/trajectory.npz
      seed-000/
        seed.json
        initial_normal.npy
        initial_partition.bin
        gw/trajectory.npz
        gw/receipt.json
        kmeans_nm/
        hs/
        chs/
        phs32/
        phs96/
      ...
      seed-030/
      hardware.json
      hardware_final.json
      environment.json
      environment-lock.txt
      conda-explicit-lock.txt
      graph_execution.json
      worker.json
      verification.json
      reports/
        trajectories.csv
        graph_method_summary.csv
```

The worker-local layout also contains EVA factor arrays, two-slot checkpoints, rounding checkpoints, local worker state and publication staging. None of those local-only artifacts is required to rescore the published final partitions.

```text
experimentNNN/
  experiment_manifest.json
  experiment_manifest.sha256
  dataset_manifest.json
  dataset_registry.csv (when a registry CSV exists)
  protocol.yaml
  hardware.json
  hardware_final.json
  hardware_final-attemptNNN.json
  environment.json
  environment-lock.txt
  execution.json
  execution-attemptNNN.json
  resource_usage.json
  resource_usage-attemptNNN.json
  events.jsonl
  events.jsonl.sha256
  artifact_manifest.json
  verification.json
  reports/
    trajectories.csv
    graph_method_summary.csv
    trajectory_summary.json
  graphs/
    gNNN-graph-name/
      identity.json
      graph.json
      coverage.json
      factor_reference.json
      eva_summary.json
      eva/
        checkpoint.json
        factor-0.npy or factor-1.npy
        trajectory.npz
      seed-000/
        seed.json
        initial_normal.npy
        initial_partition.bin
        gw/
          trajectory.npz
          receipt.json
        kmeans_nm/
        hs/
        chs/
        phs32/
        phs96/
      seed-001/
      ...
      seed-030/
```

## Distributed publication transaction

A graph bundle is complete only when all required seed/method trajectories are present and local independent verification passes. The publisher writes `artifact_manifest.json`, then `COMPLETED.json` with the manifest digest, and commits the entire graph directory in one ordinary Git commit. The remote commit is fetched back and every artifact SHA-256 is verified before the worker records the graph as remotely complete. A partial graph is never represented by `COMPLETED.json`.

`artifact_manifest.json` lists every published file except itself and `COMPLETED.json`; the completion marker binds the manifest checksum. Git LFS is forbidden for result paths. Files above 90 MiB are split into checksummed 40 MiB chunks with a reassembly manifest; residual oversized blobs are rejected.

## Identity layers

- **Campaign identity:** frozen protocol SHA-256, exact clean source Git commit SHA and source fingerprint, benchmark/graph selection and registry checksum, exact seed ID list, master seed, six methods, EVA/rounding parameters, requested backend policy, storage, thread settings and worker count. It is common across all eight VMs. Machine name and transient resource measurements are excluded; stable hardware and software/Conda fingerprints are included in the shared identity.
- **Graph identity:** original file SHA-256, parser/format metadata, canonical weighted CSR graph SHA-256, stable graph ID/name, vertex/edge counts and reference provenance.
- **Factor identity:** EVA factor SHA-256, shape, dtype, rank, selected backend/configuration, convergence receipt and independent objective/feasibility audit. The factor array remains worker-local; the published `factor_reference.json` records its identity and dimensions without a local path.
- **Seed identity:** visible seed ID `0..30`, master seed, stable dataset/graph IDs, RNG stream IDs, PCG64 algorithm and exact `SeedSequence` entropy tuple. The verifier regenerates the initial normal.
- **Paired initialization:** normalized initial-normal SHA-256, packed initial-partition SHA-256 and independently recomputed initial cut. All six methods share these exact bytes.
- **Method RNG identity:** method code plus independent proposal/fallback entropy tuples.
- **Trajectory identity:** method, factor hash, seed/initialization identity, numeric trace SHA-256, final packed partition and independent cut score. The packed final partition is published to permit independent cut recomputation.

## EVA trace (`graphs/.../eva/trajectory.npz`)

- `sweep`, `objective`, `relative_objective_window`, `max_row_angle`;
- `unit_norm_error`, `stationarity_angle`, `audit_performed`;
- `color_update_wall_ns`, `objective_eval_wall_ns`, `audit_wall_ns`;
- `sweep_wall_ns`, `sweep_cpu_ns`, `cumulative_wall_ns`, `cumulative_cpu_ns`.

The EVA JSON summary also identifies `first_sweep_wall_ns`, `first_sweep_cpu_ns` and `first_sweep_includes_backend_first_use`; lazy compilation/device first-use is included in the first EVA sweep rather than hidden in setup.

Unaudited residual values are stored as NaN in the numeric NPZ; the JSON summary/checkpoint uses null. The last cumulative values must match the EVA summary.

## Rounding trace (`seed-NNN/<method>/trajectory.npz`)

- `round`, cumulative `directions`/`assignments`/`intervals`, per-round `round_directions`/`round_assignments`/`round_intervals`/`round_invalid`, `cut`, `best`;
- `wall_ns`, `cpu_ns`, `round_wall_ns`, `round_cpu_ns`;
- `stagnation_wall_ns`, `improved`, `invalid`, `rss_bytes`;
- `candidate_partition_sha256`, `incumbent_partition_sha256`;
- `best_partition` (packed binary final incumbent).

The candidate/incumbent partition hashes support deterministic replay. Intermediate candidate partitions are not all stored, avoiding an enormous duplicate of graph-sized bit vectors. A replay to the recorded round count recomputes every candidate partition and compares hashes/scores.

## Receipts and timing

Each method `receipt.json` stores the stop reason, round/direction/assignment/interval counts, best/initial cuts, algorithm wall/CPU time, trace wall/CPU time, warm-up time, checkpoint I/O time, calendar elapsed time, time-to-best, best-found and last-improvement positions/times, configured budget/patience, observed stagnation, stop-threshold and wall-budget overshoot, peak RSS, UTC start/stop/finish, seed/RNG identities and all hashes.

Rounding algorithm wall/CPU excludes JIT warm-up, checkpoint I/O and resume downtime; EVA algorithm time includes any lazy backend/JIT first-use in its first sweep. Calendar elapsed includes interruptions/downtime. Stop-time wall may be slightly later than the last trace timestamp because the stop condition is checked at round boundaries. The checkpoint-I/O accumulator measures observed non-terminal writes; the final terminal checkpoint write is excluded, and a crash before the final receipt may omit the last periodic write. Calendar elapsed still includes this time. The separate wall-budget overshoot field also reports a cap overrun when another stopping condition (for example stable labels or a certificate) terminates the method after a long final round.

## Campaign event log and artifact inventory

`events.jsonl` is an append-only lifecycle log: campaign attempt, graph, EVA, seed, method, failure and execution-completion events. `events.jsonl.sha256` binds the final log bytes. `artifact_manifest.json` lists immutable raw artifacts with relative path, byte size and SHA-256. Mutable campaign/verification summaries and regenerable `reports/` are excluded and can be rebuilt.

## Verification levels

1. **Structural verification:** expected files, hashes, manifest identities, event log, seed coverage and receipts.
2. **Numerical verification:** independent graph parse/hash, EVA objective and factor feasibility/stationarity, paired initial partition, final cut score, trace monotonicity/counter/timing invariants.
3. **Deterministic trajectory replay:** optionally rerun selected/all methods to their recorded number of rounds, then compare candidate/incumbent cut traces, partition hashes and final partition. Replay deliberately ignores wall-time differences; time-based stopping can stop at a different round on a different machine/load.

`hyperplane-sweep verify --run-dir ... --replay` replays all seed IDs. Use `--replay-seeds 0,15,30` to replay a selected audit subset. Full replay can be as expensive as the original rounding campaign.


## Reference registry snapshot and optimum-target receipts (protocol v6)

Every campaign root contains reference_registry.csv, an exact copy of the benchmark-specific reference CSV selected for that campaign. dataset_manifest.json records reference_registry_path, reference_registry_sha256 and reference_registry_snapshot. Resume and verification reject a missing, changed or checksum-mismatched reference registry.

Each graph.json and method receipt preserves reference_cut, reference_status, reference_basis, reference_source_url, reference_table, reference_registry_sha256, stop_on_reference_optimum and reference_tolerance. The RoundingConfig identity records reference_target, stop_on_reference_target, reference_target_tolerance and source provenance.

For BiqMac, a method receipt with stop_reason=published_optimum_reached must show that its own best_cut reached the published target within tolerance, that the trajectory stopped on the first target hit, and that certified_optimum_claimed is false. The six methods and 31 seeds remain independent trajectories. G-Set and SNAP references are descriptive and are not enabled as stopping targets.
