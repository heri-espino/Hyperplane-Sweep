# Handoff — Hyperplane-Sweep 0.8.1.dev0

**Active protocol:** `configs/protocol.yaml` (`hyperplane-sweep-protocol-v6`)

## Canonical scientific design

- Rounding seed IDs are exactly `0..30` (31 paired starts); master seed 2026 is a separate PCG64 `SeedSequence` root.
- One EVA factor per graph is shared by GW, KMeansNM, HS, CHS, PHS32 and PHS96.
- G-Set and native BiqMac use `min(n, ceil(sqrt(2*(n+1))))`; SNAP/DIMACS10 uses exactly rank 100.
- EVA uses float32 factor storage and float64 local-field/objective accumulation. Production EVA requires physical CUDA; no CPU fallback exists.
- G-Set/SNAP: 1,000-second active wall-clock maximum; non-KMeans methods stop only after both 10 non-improving native iterations and 60 seconds without improvement. KMeansNM stops at a fixed point.
- BiqMac: 178 published optimum targets are loaded from the official library registry. Each method/seed stops immediately when its own incumbent reaches its published target within 1e-6; otherwise it stops at 300 active wall-clock seconds. A hit is recorded as published_optimum_reached, not as an independently audited certificate. KMeansNM retains its fixed-point stop. A target exceedance beyond tolerance is a hard reference/objective mismatch.
- Iteration semantics are method-native: GW one sampled hyperplane; KMeansNM one Lloyd update; HS/CHS one complete arc sweep; PHS32 one batch of 32; PHS96 one batch of 96.

## CUDA EVA and CPU rounding

- Production EVA requires a physical NVIDIA CUDA device. There is no `auto` backend, CPU fallback, hybrid EVA, rank reduction or precision reduction.
- CUDA event timing is recorded per EVA sweep for device work during color updates. EVA wall time, process CPU time and CUDA event time are distinct and must not be added together.
- Rounding is CPU-based. The canonical worker count is 32 logical processors, set with `--threads 32` and `NUMBA_NUM_THREADS=32` before Python starts.
- PHS32 uses a persistent 32-worker `ThreadPoolExecutor` for 32 independent candidate arcs. PHS96 uses the same 32 workers in three waves of 32 candidates. The Numba arc kernel releases the GIL.
- CPU-seconds use process-wide `time.process_time_ns()` and include threads in this process. Wall seconds use `time.perf_counter_ns()`. Direct per-iteration timings are recorded separately from cumulative active totals, which include inter-iteration orchestration.

## Six-VM execution

All six VMs check out the same clean, tagged source commit. Only worker ID and worker index differ. Every worker must use the same `--threads 32`, campaign identity, benchmark, graph selection, seeds, master seed, stopping policy and source commit.

Example VM 01:

```powershell
$env:NUMBA_NUM_THREADS = "32"
hyperplane-sweep worker --benchmark gset --campaign-id experiment001 `
  --graphs all --worker-id PCAG103A-13 --worker-index 0 `
  --worker-count 6 --max-graphs 3 --threads 32 --fetch-missing
```

Repeat the same command after an ordinary shutdown. Local checkpoints resume the active graph. After complete local-storage loss, the worker skips graph bundles already committed to GitHub and recomputes unfinished graphs from EVA.

## Publication contract

Each verified complete graph is one immutable atomic Git commit under `results/<benchmark>/<campaign-id>/graphs/<graph>/`. GitHub is the durable source of truth. A graph is complete only after its commit has been fetched back and every artifact checksum has been verified. Git LFS is forbidden; ordinary Git blobs and the publisher's checksummed chunking policy are used. Never force-push or overwrite a completed graph. EVA factor arrays and active checkpoints remain local; the published factor hash/receipt permits an independent verifier to re-solve EVA.

## Validation status and release gates

This source package contains the v0.8.0 code and updated protocol. The new reference-target stopping changes and regression tests are in the development branch; tests and physical GPU workflows have not been executed during this turn. No previous-release validation claim is carried forward as v0.8.0 evidence. Before definitive campaigns, complete code/test validation, physical NVIDIA CUDA event/kernel validation, 32-worker CPU concurrency/timing validation, Windows clean installation, six-VM GitHub concurrency/authentication test, VM shutdown/reset test, full dataset/reference audit and independent end-to-end verification. See `docs/RELEASE_GATES.md`.

No definitive full benchmark campaign or journal result is claimed by this source package.


## Reference registries

- G-Set: data/benchmarks/references/gset-reference-values.csv (71 descriptive reported feasible/best-known values; no early stop).
- SNAP: data/benchmarks/references/snap-eva-table3-reference.csv (15 EVA Table 3 baselines; adaptive remains unresolved; no early stop).
- BiqMac: data/benchmarks/references/biqmac-reference-values.csv (178 published optimum targets from Tables 6–10; per-method/per-seed early stop).
- Each campaign snapshots its selected reference CSV and records SHA-256. The verifier checks the snapshot, row mapping, stop reason and target hit.


## PCAG103A-13 BiqMac pilot

The dedicated workflow is `.github/workflows/biqmac-pcag103a13-pilot.yml`. It runs the CPU test suite first, then targets a self-hosted Windows X64 runner and checks that its machine name is exactly PCAG103A-13 before any benchmark execution.

The pilot is intentionally restricted to `g05_60.0`, seed 0, and all six methods. It fetches/audits the BiqMac archive, checks the complete 178-row reference mapping, refreshes and commits `provenance/SHA256SUMS`, checks the worker dry-run, and then executes one graph-level worker shard. The worker publishes the independently verified bundle to this feature branch under `results/biqmac/experiment001/graphs/`. It uses the 300-second per-method/seed cap and published-optimum stopping; no full campaign is launched.

After the workflow completes, inspect its run log, the remote campaign status, the published graph bundle and each method receipt. Confirm that target hits are labelled `published_optimum_reached`, never `certified_optimum`, and that only the matching method/seed stops. Do not expand to all 178 graphs or 31 seeds until this pilot and the physical CUDA checks pass.
