# Release gates

**Current campaign scope:** the first pilot is G-Set G1, seed ID 0, on PCAG103A-13. The distributed campaign is G-Set/SNAP only and uses eight workers. BiqMac is excluded from this pilot and its results. — Hyperplane-Sweep 0.8.1.dev0

An implemented feature or passing software test does not by itself close a scientific, hardware or publication release gate. Every gate requires retained evidence. Production EVA is CUDA-only: there is no CPU fallback.

## Implemented in this source package

- [x] One canonical protocol: `configs/protocol.yaml`, seed IDs `0..30`, master seed 2026.
- [x] Benchmark rank rules: G-Set/BiqMac `min(n, ceil(sqrt(2*(n+1))))`; SNAP/DIMACS10 exactly 100.
- [x] Six rounding methods with paired initial partitions and method-specific deterministic random streams.
- [x] CUDA-only production backend selection; CPU fallback, automatic backend selection and hybrid EVA are disabled.
- [x] Device/driver preflight before production input fetch/output creation and graph-specific VRAM preflight before EVA allocation.
- [x] Explicit failure on missing CUDA, CUDA simulator, initialization failure or insufficient VRAM; no silent rank/precision/backend changes.
- [x] CPU parallel rounding, graph loading, objective/score auditing and independent verification.
- [x] Canonical CPU rounding worker count 32; CLI/worker defaults use `--threads 32` and reject insufficient CPU affinity/Numba thread capacity.
- [x] PHS32/PHS96 use a persistent 32-worker CPU candidate pool over the Numba `nogil` arc kernel; PHS96 processes three waves of 32.
- [x] G-Set/SNAP stopping policy: 10 consecutive non-improving native iterations, KMeansNM fixed-point stopping, 500,000-iteration ceiling; wall time is telemetry only.
- [x] BiqMac published-optimum stopping implementation: one method/seed stops at its pinned published target or 300-second cap; KMeansNM fixed-point stopping. Test validation is pending.
- [x] Direct per-iteration CPU/wall timers are distinct from cumulative active process/wall totals.
- [x] EVA CUDA-event time is recorded separately per sweep; campaign resource monitoring samples system-wide GPU utilization and VRAM.
- [x] Deterministic eight-worker registry-order graph assignment and graph-atomic ordinary-Git publication.
- [x] Local checkpoint resume, remote completed-graph detection and recovery after local storage reset.
- [x] Per-sweep/per-iteration traces, timing semantics, hardware/software provenance, checksums and independent verification.
- [x] Local bare-Git tests for concurrent publication, immutable graph paths and remote artifact verification.

## Software validation required for this release

- [ ] Run the complete test suite in the documented clean environment and record the exact command/result in `provenance/VALIDATION.md`.
- [ ] Verify production CLI rejects obsolete/unknown commands and exposes no CPU/auto/hybrid backend option.
- [ ] Verify missing CUDA fails before data fetching, run-directory creation or graph execution.
- [ ] Verify CUDA simulator is rejected by production commands.
- [ ] Verify graph-specific insufficient-VRAM preflight fails without rank, precision, storage or backend changes.
- [ ] Verify low-level CPU tests remain isolated from the production CLI.
- [ ] Verify PHS32/PHS96 persistent worker-pool concurrency and deterministic result parity at 1 and 32 workers.
- [ ] Verify all eight VMs use the same frozen `--threads 32` setting and sufficient CPU affinity.
- [ ] Complete the read-only eight-VM runner preflight: unique custom labels/hosts, physical CUDA, identical hardware/software fingerprints, explicit Conda locks, NTP synchronization, 32-thread capacity and exact G-Set/SNAP shards.
- [ ] Verify per-iteration CPU/wall timings, cumulative timing bounds and CPU-seconds semantics.
- [ ] Verify iteration-only stopping uses exactly 10 consecutive non-improving native iterations and never uses wall time.
- [ ] Verify all 178 BiqMac reference names/families/vertex counts match the downloaded archive manifest.
- [ ] Verify each BiqMac method/seed stops on its first published-optimum hit, without stopping any other method or seed.
- [ ] Verify a candidate cut exceeding the published target beyond tolerance fails as a reference/objective mismatch.
- [ ] Verify G-Set and SNAP reference values never trigger early stopping.
- [ ] Verify BiqMac stops only at its published optimum target, KMeansNM fixed point or 300-second cap; published target hits are not certified_optimum claims.

## Physical NVIDIA GPU validation

- [ ] Run on the target NVIDIA VM hardware with the exact supported driver, CUDA runtime and `numba-cuda` versions.
- [ ] Verify the CUDA kernel against the CPU reference on small signed/weighted graphs and representative ranks.
- [ ] Measure objective, feasibility, stationarity and numerical parity after full EVA convergence.
- [ ] Validate memory estimates, safety reserve, large color-class chunking and failure behavior on insufficient VRAM.
- [ ] Measure GPU utilization, VRAM, host RAM, CPU utilization and end-to-end EVA time on representative G-Set, SNAP and BiqMac graphs.
- [ ] Validate CUDA-event per-sweep timing against an independent profiler on the target physical NVIDIA GPU; document what device operations are inside/outside the event interval.
- [ ] Confirm CUDA failure never falls back to CPU and no partial graph is marked complete.

## Windows and eight-VM operational validation

- [ ] Confirm each self-hosted Windows Actions runner uses the existing user-owned `hyperplane-sweep` Conda environment; for PCAG103A-13, verify the `environment.pcag103a13.yml` CUDA 13.2 overlay, Conda-managed `numba-cuda`, and DLL resolution from `Library/bin` with `CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1`. Verify its Python executable/prefix, NVIDIA driver, 32-CPU affinity and non-administrator operation. Do not use system Python, `actions/setup-python` or global pip on these runners.
- [ ] Clean Windows 11 installation using `install.bat` on a physical NVIDIA VM.
- [ ] Run eight simultaneous physical VMs against a dedicated GitHub test branch with the same campaign identity and distinct worker indices.
- [ ] Force overlapping pushes and verify fetch/rebase/retry, completion markers and immutable graph identities.
- [ ] Test real GitHub authentication, Contents write permissions, branch protection and credential renewal without exposing tokens.
- [ ] Shut down/restart a VM during EVA and during rounding; verify local checkpoint resume.
- [ ] Erase a VM's local storage after several graphs are published; verify it skips completed graphs and recomputes only unfinished graphs.
- [ ] Simulate GitHub outage during publication; verify local verified results remain and publication retries without recomputing completed trajectories.
- [ ] Test worker reassignment only after confirming the original worker has stopped.
- [ ] Audit repository growth and ensure every published blob/chunk remains within the ordinary-Git size policy; Git LFS must remain unused.

## Scientific protocol and publication release

- [ ] Freeze graph lists, raw/canonical hashes, source URLs, reference CSVs/checksums/provenance, rank, precision, CUDA backend, seed IDs, RNG derivation, stopping rules, budgets, worker/thread settings and dependency lock.
- [ ] Complete the PCAG103A-13 one-graph/one-seed G-Set G1 pilot, including exact host check, physical CUDA preflight, six-method execution, graph-bundle publication and independent remote verification. BiqMac is excluded from this campaign.
- [ ] Validate all 71 G-Set, all 15 SNAP/DIMACS10 and all 178 native BiqMac instances from a clean environment.
- [ ] Verify MatrixMarket symmetry/weight semantics and parsed edge counts against official metadata.
- [ ] Audit BiqMac archive licensing, graph identity, edge semantics and any available optimum certificates.
- [ ] Classify references as independently certified optimum, published optimum target, best-known feasible, unavailable or unverified; never promote a published/best-known value to an independently certified optimum.
- [ ] Predeclare inferential endpoints, graph-level aggregation, missing-run treatment, confidence intervals, Holm family and equal-time horizons.
- [ ] Complete independent audits, method contrasts, Holm correction, graph-level inference and figure/table rebuild from raw evidence.
- [ ] Perform clean-machine reproduction from the frozen source commit, protocol snapshot, environment lock and published graph bundles.

## Operational rule

Do not start definitive campaigns until the owner approves the frozen publication configuration and all applicable CUDA, dataset, Windows and eight-VM GitHub release gates are closed. Do not claim publication readiness, physical-GPU equivalence or global optimality solely from this source package.


Reference CSVs and the official BiqMac source must be checksum-pinned before any definitive campaign. Regenerate provenance/SHA256SUMS after source and reference files are finalized.
