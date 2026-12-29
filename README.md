# Hyperplane Sweep

**Version:** 0.8.1.dev0
**Problem:** weighted Max-Cut with two parts (`k = 2`)
**Active protocol:** [`configs/protocol.yaml`](configs/protocol.yaml) — 31 paired rounding seeds by default; protocol v7.

Hyperplane Sweep solves a vector relaxation of weighted Max-Cut using EVA and then compares six rounding algorithms: **GW, KMeansNM, HS, CHS, PHS32 and PHS96**. The campaign runner performs EVA once per graph, reuses that factor across all seed IDs and methods, saves complete trajectories and provenance, and independently verifies the resulting cuts.

> **Mandatory production backend.** Every production `run` and `worker` command requires a physical NVIDIA CUDA GPU. The program checks the driver/runtime and physical device before fetching benchmark data or creating experiment output, then performs a rank-specific VRAM preflight before each EVA solve. If CUDA is unavailable, simulator-only, cannot initialize, or cannot fit the factor/graph/workspace plus safety reserve, the run aborts with an error. There is no CPU EVA fallback, automatic backend selection, hybrid production backend, rank reduction or precision reduction. CPU is used for parallel rounding, graph loading, objective/score auditing and independent verification. CUDA simulator tests validate kernel logic only; physical-GPU parity, memory behavior and speed remain release gates. See [`docs/RELEASE_GATES.md`](docs/RELEASE_GATES.md).

## 1. Install

### Windows 11 / Conda

```powershell
winget install --id Anaconda.Miniconda3 --exact
.\install.bat
```

### Python / virtual environment

```bash
python -m venv .venv
# Activate the environment; on Windows: .venv\Scripts\activate
python -m pip install -e ".[cuda,test,analysis]"
python -m pytest -q
```

The CUDA extra installs `numba-cuda`; it does not install an NVIDIA driver. A compatible physical NVIDIA GPU and driver are mandatory for production execution. Verify the device before a run:

```bash
python -c "from numba import cuda; print(cuda.is_available())"
hyperplane-sweep hardware
```

A `True` device check confirms availability, not performance or scientific validation. Production commands reject CUDA simulator mode and abort if device initialization or graph-specific VRAM preflight fails.

## 2. One-command execution

### Single-machine execution

For a single-graph run (physical NVIDIA CUDA GPU required), the canonical CPU worker count is 32. In PowerShell, set `NUMBA_NUM_THREADS` before Python starts:

```powershell
$env:NUMBA_NUM_THREADS = "32"
```

```powershell
# One G-Set graph, all 31 paired seeds and all six methods
hyperplane-sweep run --benchmark gset --graphs G1 --threads 32

# Selected G-Set graphs
hyperplane-sweep run --benchmark gset --graphs G1,G2,G3 --threads 32

# SNAP/DIMACS10; EVA rank is fixed at 100
hyperplane-sweep run --benchmark snap_dimacs10 --graphs amazon,dblp --threads 32

# Native weighted Max-Cut instances from BiqMac
hyperplane-sweep run --benchmark biqmac --graphs all --threads 32
```

The default seed IDs are **`0, 1, 2, ..., 30`**. The master seed `2026` is a separate root used by the documented PCG64 `SeedSequence` derivation. `--seeds N` selects IDs `0..N-1`; `--seed-ids 0,10,30` selects an explicit subset. IDs outside `0..30` are rejected by protocol-v7.

For each graph, the program verifies and loads the graph, solves and audits EVA once, then runs all six rounding methods for each paired seed. It saves complete EVA and rounding traces, final partitions, receipts, event records, checksums and hardware/software metadata. It only marks the graph complete after independent verification passes.

### Eight-VM distributed execution

The first G-Set pilot is `experiment001` (G1, seed ID 0); the full 71-graph, 31-seed G-Set campaign is `experiment002`. SNAP has a separate benchmark-scoped campaign ID. BiqMac is excluded from the current campaign.

All eight workers must match the stable hardware and software fingerprints recorded in the campaign identity, including GPU model, compute capability, driver, Python package inventory and explicit Conda package lock. A mismatch is a hard failure. See [`docs/DETERMINISM_CONTRACT.md`](docs/DETERMINISM_CONTRACT.md).

Before any numerical campaign, complete the read-only [eight-VM runner preflight](docs/VM_RUNNER_PREFLIGHT.md). It verifies unique runner labels and physical hosts, matching hardware/software fingerprints, the existing Conda environment and explicit package lock, physical CUDA, synchronized Windows time, 32-thread capacity and exact G-Set/SNAP shards. A failed preflight must not start a graph.

For the definitive campaigns, use the `worker` command. Each of the eight VMs receives a stable worker index from `0` through `7`. The selected graph registry is divided deterministically in registry order using round-robin assignment. Each VM runs every assigned graph to completion on that VM; a graph is never split between workers.

First, commit the exact source/protocol package to GitHub and record its commit SHA. All VMs must check out that same SHA in a clean Git clone. A remote source tag is not required: the pilot writes an immutable source receipt containing the commit SHA, tree SHA, protocol SHA-256, explicit Conda lock SHA-256, pip-freeze SHA-256 and hardware-inventory SHA-256. The campaign manifest also records the source commit SHA. Do not run the publishing worker directly from an extracted ZIP: it requires a Git repository and configured GitHub remote. The worker refuses to publish from an uncommitted or untracked source tree. The pre-existing generic tag hyperplane-sweep-experiment001-source is historical and must not be retargeted or reused. Do not pull new source changes during the campaign; the publisher fetches the results branch in a temporary worktree without changing the pinned worker checkout.

    git status --short
    SOURCE_SHA=$(git rev-parse HEAD)
    git push origin HEAD:refs/heads/feature/gset-snap-deterministic-eight-vm
    # On every VM, check out the exact recorded commit:
    git fetch origin feature/gset-snap-deterministic-eight-vm
    git checkout --detach "$SOURCE_SHA"
    git status --short          # must be empty

Configure GitHub write authentication after pinning the source. The worker uses the existing `origin` remote and publishes ordinary Git blobs directly to the repository; Git LFS is explicitly disabled for `results/`.

```bash
# Run once on each VM to configure the Git credential helper
 gh auth login --hostname github.com --scopes repo
 gh auth setup-git
 git remote -v
```

All eight VMs must use the same campaign ID, benchmark, graph selection, worker count, seed IDs, master seed, thread count, backend policy, protocol, publication repository/branch and source commit. Only `--worker-id` and `--worker-index` differ. Use each index exactly once:

| VM | `--worker-id` | `--worker-index` |
|---|---|---:|
| VM 1 | `vm01` | 0 |
| VM 2 | `vm02` | 1 |
| VM 3 | `vm03` | 2 |
| VM 4 | `vm04` | 3 |
| VM 5 | `vm05` | 4 |
| VM 6 | `vm06` | 5 |
| VM 7 | `vm07` | 6 |
| VM 8 | `vm08` | 7 |

```powershell
# Set before Python/Numba starts; use the same setting on all eight VMs.
$env:NUMBA_NUM_THREADS = "32"
# VM 01 (repeat on the other VMs with their unique ID and index)
hyperplane-sweep worker --benchmark gset --campaign-id experiment002 `
  --graphs all --worker-id vm01 --worker-index 0 `
  --worker-count 8 --max-graphs 3 --threads 32 --fetch-missing
```

`--max-graphs 3` means that this invocation publishes at most three newly completed graphs from that VM's deterministic round-robin shard. For example, VM 1 receives registry positions 0, 8, 16, ... rather than necessarily receiving consecutive G1, G2, G3; this spreads large and small instances across workers. Run the exact same command again after restarting the VM: the worker checks GitHub first, skips every graph already published, resumes any interrupted local graph from its checkpoints, and continues with the next assigned graph. Remove `--max-graphs` to let the worker process its entire shard.

For SNAP, all eight workers use the same campaign options, changing only the benchmark and worker index:

```powershell
hyperplane-sweep worker --benchmark snap_dimacs10 --campaign-id experiment001 `
  --graphs all --worker-id vm01 --worker-index 0 `
  --worker-count 8 --max-graphs 3 --threads 32 --fetch-missing


```

CUDA is mandatory; there is no flag to disable the requirement and no CPU fallback. Every VM must pass the physical-device/driver preflight and each graph must pass its rank-specific VRAM preflight. If a VM cannot fit the prescribed rank and precision, it must not run that graph. Do not silently change rank, precision or backend.

The CPU performs rounding, graph loading, scoring and verification while CUDA solves EVA. The canonical rounding worker count is **32 logical CPU workers**. Set `NUMBA_NUM_THREADS=32` before Python starts and pass `--threads 32` to all eight workers. The runner checks CPU affinity and Numba's configured maximum; it refuses to silently cap a requested count. PHS32 evaluates 32 candidates with up to 32 concurrent CPU workers. PHS96 evaluates 96 candidates in three waves of 32 using the same persistent pool. GW, HS and CHS each evaluate one candidate per iteration; they do not spawn 32 candidate tasks. KMeansNM performs one Lloyd update per iteration. BLAS is limited to one thread to avoid nested oversubscription. No hybrid CPU/GPU EVA path is part of the production implementation. Enable Windows Time/NTP on all eight VMs: process durations use monotonic clocks, while cross-shutdown graph calendar time uses UTC timestamps. Hardware receipts record NTP synchronization status/source at the start and end of each graph. On Windows, inspect `w32tm /query /status`; a `Local CMOS Clock` source or unknown synchronization status must be resolved before the definitive campaign.

**Shutdown and reset semantics:**

- An ordinary VM shutdown preserves local checkpoints. On restart, the same worker command resumes an interrupted graph from its last valid EVA/rounding checkpoint.
- A complete VM storage reset destroys any unpublished partial graph. The worker re-reads the GitHub campaign and graph completion markers, skips all committed graphs, and recomputes only unfinished graphs from EVA.
- A graph is considered durable only after its verified graph bundle has been committed and fetched back from GitHub successfully. If publication fails, the local graph remains complete but is not marked remotely complete; rerunning the command retries publication without recomputing its completed trajectories.

If a worker is permanently lost, reassign its unfinished graphs only after confirming that the original worker is stopped. Keep the campaign selection unchanged and use a new worker ID:

```powershell
hyperplane-sweep worker --benchmark gset --campaign-id experiment002 `
  --graphs all --reassign-graphs G1,G7,G13 --worker-id RECOVERY-VM `
  --worker-index 0 --worker-count 8 --fetch-missing
```

Monitor published coverage from any cloned worker repository:

```bash
hyperplane-sweep remote-status --benchmark gset --campaign-id experiment002 --graphs all
```

The default publication branch is `main`. If branch protection prevents direct worker pushes, use an unprotected results branch consistently on all VMs, for example `--branch experiment-results`. Concurrent graph commits use fetch/rebase/retry; the publisher never force-pushes or overwrites an existing completed graph. Each graph is one atomic commit containing all 31 seeds × six methods (186 trajectories by default), final packed partitions, iteration histories, receipts, hardware/software metadata, graph-level start/finish/calendar timing, verification and a SHA-256 artifact manifest. `remote-status` also reports the publication commit and timestamp. EVA factor arrays and active checkpoints remain local to the VM. No Git LFS is used. Oversized artifacts are automatically split into checksummed 40 MiB ordinary-Git chunks and reassembled by verifiers; any residual blob above 90 MiB is rejected. `remote-status` reports total graph-bundle payload bytes for storage-growth monitoring (excluding Git pack/history overhead).

### Inspect and independently verify published results

```bash
# Ensure the original graph is locally available to the verifier
hyperplane-sweep fetch --benchmark gset --graphs G1

# Verify published artifacts, paired seeds, all final partitions and cut scores
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment002 --graph G1

# Re-solve EVA, compare its factor/objective and verify initial projections
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment001 --graph G1 --recompute-eva

# Re-solve EVA and replay all six methods to their recorded native iteration counts
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment001 --graph G1 --replay
```

The published bundle includes initial and final partitions so an independent verifier can recompute every cut directly from the original graph. It deliberately excludes the EVA factor; `--recompute-eva` reconstructs it from the frozen graph, protocol, source and PCG64 factor stream. Before `--recompute-eva` or `--replay`, check out the exact source commit SHA recorded in `campaign.json` and ensure `git status --short` is empty; the verifier rejects a different or dirty source checkout. Exact factor/trajectory replay is expected only when the source, backend and numerical environment reproduce the original computation. On different GPU hardware, the verifier also reports numerical objective agreement; bitwise equality is not promised across devices.

For local inspection, use `hyperplane-sweep status --run-dir ...`, `verify --run-dir ...`, `verify --run-dir ... --replay` and `report --run-dir ...`.

## 3. Mathematical problem and EVA relaxation

### 3.1 Weighted Max-Cut

Let `G = (V, E, w)` be an undirected weighted graph with `n = |V|` vertices and edge weights `w_ij`. A cut is a binary assignment `x_i in {0,1}`. Its weight is

\[
C(x)=\sum_{(i,j)\in E} w_{ij}\,\mathbf 1[x_i\ne x_j].
\]

The graph loader retains signed and real-valued weights. The solver's cut scorer independently recomputes this expression from the original parsed graph.

### 3.2 Vector relaxation

For a prescribed embedding rank `p`, EVA maintains one unit vector `y_i in R^p` per vertex, with `||y_i||_2 = 1`. The implemented factor objective is

\[
F(Y)=\frac12\sum_{(i,j)\in E}w_{ij}\left(1-y_i^\top y_j\right),
\qquad Y=(y_1,\ldots,y_n)^\top.
\]

The benchmark rank policy is:

| Benchmark | EVA rank |
|---|---|
| G-Set | `p = min(n, ceil(sqrt(2(n+1))))` |
| SNAP/DIMACS10 | Exactly `p = 100` |
| Native BiqMac Max-Cut | `p = min(n, ceil(sqrt(2(n+1))))` |

The implementation never silently reduces rank or precision. Production EVA is CUDA-only; there is no automatic backend selection or CPU fallback. Missing CUDA, driver failure or insufficient VRAM aborts the graph.

### 3.3 Initialization and coordinate update

The initial factor rows are independent standard-Gaussian vectors normalized to the unit sphere:

\[
y_i^{(0)}=\frac{z_i}{\lVert z_i\rVert_2},\qquad z_i\sim\mathcal N(0,I_p).
\]

For vertex `i`, define its weighted local field

\[
h_i=\sum_{j\in N(i)}w_{ij}y_j.
\]

The coordinate maximizer used by the implementation is

\[
\boxed{y_i\leftarrow-\frac{h_i}{\lVert h_i\rVert_2}}\quad\text{when }\lVert h_i\rVert_2>10^{-15}.
\]

If the local field is numerically zero, the previous row is retained. The objective is recomputed after each full sweep. A decrease larger than `1e-7 * max(1, abs(previous_objective))` raises an arithmetic error rather than being accepted silently.

### 3.4 Graph coloring and parallel execution

A deterministic greedy coloring partitions the vertices into independent color classes `C_1,...,C_q`. No two vertices in the same class are adjacent. EVA processes color classes sequentially; within a class, each vertex's local field depends only on rows from other classes, so the rows in the current class can be updated concurrently. This is a multicolor block-coordinate-ascent schedule.

**CPU reference kernel (isolated tests/development only):** `src/hyperplane_sweep/eva/cpu_backend.py` uses Numba-compiled `parallel=True` / `prange` over the vertices in a color class. The production CLI never selects CPU EVA. The factor is stored in float32 by the active protocol; local-field and objective accumulation use float64.

**CUDA backend (parallel implementation; physical-GPU validation pending):** `src/hyperplane_sweep/eva/cuda_backend.py` uses Numba CUDA kernels. For each independent color class:

1. A first kernel launches one CUDA block per vertex row. Threads in that block cooperate over embedding coordinates and compute the weighted local field `h_i` from the CSR adjacency.
2. A second kernel reduces the squared local-field norm and row dot product within the block, computes the maximum-update cosine, and writes the normalized coordinate maximizer `-h_i / ||h_i||`.
3. The color classes are still processed sequentially, preserving the multicolor coordinate-ascent schedule; vertices within a class are updated in parallel. A rank-aware workspace bounds local-field staging, so a large class is split into chunks without changing the independent-set update semantics.
4. The factor and CSR graph stay on the GPU across sweeps. CUDA events measure device elapsed time for color-update work, including kernels and associated row/cosine transfers. At the end of each sweep the factor is copied to host for objective evaluation, convergence auditing and checkpointing. The full-factor copy is included in sweep wall time but is outside the CUDA-event interval.

The production CUDA backend requires the complete factor, graph CSR arrays and workspace to fit in device memory. It performs a physical-device and graph-specific memory preflight and raises an explicit error when the required allocation plus safety reserve does not fit. Production execution never falls back to CPU and never reduces rank or precision. The CPU EVA kernel is retained only for low-level unit tests/development; the production CLI does not expose it. CPU parallelism is used for the six rounding algorithms, graph loading, objective evaluation and independent verification.

The CUDA kernels have been checked against the CPU update under Numba's CUDA simulator. That validates kernel logic only; a physical NVIDIA GPU is still required to validate driver compatibility, numerical parity, memory use and speed. There is no production hybrid EVA implementation and no claim of simultaneous CPU/GPU coordinate updates.

To run a one-graph production integration test on a supported NVIDIA machine:

```bash
python -m pip install -e ".[cuda,test,analysis]"
hyperplane-sweep run --benchmark gset --graphs G1 --seeds 1
```

Record the GPU model, VRAM, driver and runtime from the campaign metadata. A successful import or simulator test is not evidence of physical-GPU performance or numerical equivalence.

### 3.5 EVA convergence: exact implemented criterion

The active protocol uses these defaults:

| Parameter | Default |
|---|---:|
| Minimum sweeps | 50 |
| Maximum sweeps | 10,000 |
| Objective comparison window | 20 sweeps |
| Relative objective tolerance | `1e-5` |
| Maximum row angular movement | `1e-3` radians |
| Maximum unit-norm error | `1e-6` |
| Maximum stationarity angle | `1e-3` radians |

Let `F_t` be the objective after sweep `t`. The relative change over the 20-sweep window is

\[
\Delta_t=\frac{F_t-F_{t-20}}{\max(1,|F_{t-20}|)}.
\]

For the latest sweep, let

\[
\theta_t=\max_i\arccos\!\left(\operatorname{clip}
  (\left(y_i^{(t-1)}\right)^\top y_i^{(t)},-1,1)\right),
\]

the largest angular movement of any factor row. Once at least 50 sweeps have completed, the solver declares candidate convergence only if

\[
-10^{-7}\le\Delta_t\le10^{-5}
\quad\text{and}\quad
\theta_t\le10^{-3}.
\]

It then performs an independent factor audit. Define the maximum unit-row error

\[
e_{\rm unit}=\max_i\left|\lVert y_i\rVert_2-1\right|
\]

and the maximum stationarity angle
\[
\theta_{\rm stat}=\max_{i:\lVert h_i\rVert_2>10^{-15}}\arccos\!\left(\operatorname{clip}\left(\frac{-y_i^\top h_i}{\lVert y_i\rVert_2\lVert h_i\rVert_2},-1,1\right)\right),
\]
between `y_i` and the negative local field `-h_i`, ignoring zero local fields. Convergence is accepted only if

\[
e_{\rm unit}\le10^{-6},\qquad
\theta_{\rm stat}\le10^{-3}\text{ radians}.
\]

All four tests are required. If the solver reaches 10,000 sweeps without passing them, the stop reason is `sweep_limit`, not `converged`, and the rounding stage is not started. A converged factor is a numerically stationary point of this nonconvex factorized problem; it is **not** a certificate of global SDP optimality or a Max-Cut optimum.

EVA checkpoints are written periodically (300 seconds by default) using a two-slot checkpoint protocol with a SHA-256 receipt. The checkpoint stores the factor, sweep count, objective history, per-sweep trace, convergence diagnostics and solver identity. The saved EVA `trajectory.npz` records each sweep's objective, relative-window change, maximum row angle, audit residuals/flags, color-update/objective/audit phase times, sweep wall/CPU time, CUDA-event device time and cumulative wall/CPU/GPU device time. Setup and checkpoint I/O are reported separately in `eva_summary.json`; the first EVA sweep is separately identified and includes any lazy JIT/backend first-use cost.

## 4. The six rounding algorithms

All six methods use the same EVA factor for a graph. For each start, one normalized initial normal `r_0` is generated from a deterministic PCG64 stream, and the initial partition is

\[
x_i^{(0)}=\mathbf1[y_i^\top r_0>0].
\]

The same `r_0` and `x^(0)` are passed to every method for that graph/seed. The visible seed IDs are `0..30`; the master seed, stable dataset/graph IDs, stream ID and method code form a documented `SeedSequence` tuple. Initialization uses a shared stream, while proposal and fallback streams are independent per method. The deterministic method execution order is saved in `seed.json` but does not determine random numbers.

### 4.1 GW — Goemans–Williamson random hyperplane

At each round, sample `z ~ N(0,I_p)`, normalize `r = z/||z||`, and assign

\[
x_i=\mathbf1[y_i^\top r>0].
\]

The cut is evaluated on the original weighted graph. GW retains the best incumbent seen across sampled hyperplanes. It is a random-hyperplane sampler; it does not perform an angular sweep.

### 4.2 KMeansNM — spherical two-means / Lloyd rounding

Given the current binary labels, calculate the two cluster sums

\[
s_k=\sum_{i:x_i=k}y_i,\qquad k\in\{0,1\},
\]

and normalize them to obtain spherical cluster centers `c_0,c_1`. Reassign each vertex according to the sign of

\[
y_i^\top(c_1-c_0),
\]

with deterministic tie handling. If a cluster sum is degenerate, the implementation uses a seeded factor row as a fallback center. The algorithm repeats Lloyd assignments and stops immediately when labels are unchanged (`stable_labels`). The best cut incumbent is retained separately from the current Lloyd labels.

### 4.3 HS — Hyperplane Sweep

HS starts from the current unit normal `r`. It samples a Gaussian proposal, projects it onto the tangent space of the sphere at `r`, and normalizes the result:

\[
v=\frac{z-(z^\top r)r}{\lVert z-(z^\top r)r\rVert},
\qquad r(\alpha)=\cos\alpha\,r+\sin\alpha\,v.
\]

Along this great-circle arc, each vertex changes side only when

\[
y_i^\top r(\alpha)=0.
\]

The implementation computes and sorts these angular events, groups coincident events, updates the cut incrementally as vertices cross, and evaluates every open interval between consecutive events. It selects the best interval and reconstructs a representative normal at that interval's midpoint. The reconstructed partition and score are independently checked; an invalid reconstruction falls back to the incumbent. This is an exact one-dimensional interval search along the selected arc, not an exhaustive search over all possible hyperplanes in `R^p`.

### 4.4 CHS — centroid-guided Hyperplane Sweep

CHS uses the same exact angular event sweep as HS but changes the tangent direction proposal. When the previous round improved the incumbent, it forms a direction from the normalized difference between the two current cluster centroids, projects that direction into the tangent space at `r`, and normalizes it. If this centroid direction is degenerate, or the previous round did not improve, CHS falls back to a random tangent direction. The purpose is to exploit the geometry of the current partition while retaining the exact one-dimensional sweep for each proposed arc.

### 4.5 PHS32 — 32-direction Parallel Hyperplane Sweep

PHS32 generates 32 random tangent directions at the current incumbent normal and evaluates 32 HS arcs in one batch. All candidates in a batch are evaluated against the same incumbent; the incumbent is not changed midway through the batch. After all candidates finish, the best strict improvement is accepted. Candidate evaluation uses a persistent CPU `ThreadPoolExecutor` with up to 32 workers; the Numba arc kernel releases the GIL, so independent candidate sweeps can execute concurrently. Ties retain the earliest incumbent/candidate under the implementation's strict-improvement rule.

### 4.6 PHS96 — 96-direction Parallel Hyperplane Sweep

PHS96 is the same batched algorithm as PHS32, with 96 tangent directions per iteration. It uses the same persistent 32-worker CPU pool and processes the 96 candidates in three bounded waves of 32. It increases proposal width and work per iteration; it does not change the underlying one-dimensional arc-search procedure.

### 4.7 Common incumbent and score rules

A new candidate replaces the incumbent only when its cut improves by more than `1e-8`. The best partition is retained even if a later current state has a lower cut. At termination, the best partition is rescored independently on the original graph; a mismatch is an error. Each iteration trace records the explicit iteration index, candidate/incumbent cut, per-iteration and cumulative direction/assignment/interval/invalid counters, direct per-iteration and cumulative wall/CPU time, improvement flag, elapsed stagnation, invalid candidates, process RSS and candidate/incumbent partition hashes. PHS candidate directions are secondary work counters; the primary convergence axis is the native algorithm iteration. The receipt records the stop reason, first/last attempt timestamps, stop-detected and finish timestamps, time-to-best, last improvement, configured budget, stop-time and wall-budget overshoot, JIT warm-up and checkpoint I/O.

## 5. Rounding stopping rules and computational comparability

A **native algorithm iteration** is defined as follows:

| Method | One iteration |
|---|---|
| GW | One random hyperplane and partition evaluation |
| KMeansNM | One complete Lloyd assignment/update |
| HS | One complete hyperplane-arc sweep |
| CHS | One complete centroid-guided hyperplane-arc sweep |
| PHS32 | One complete batch of 32 candidates |
| PHS96 | One complete batch of 96 candidates |

The primary convergence plots use incumbent cut quality against native iteration count. Direction, assignment and interval counts remain secondary work diagnostics. Since a PHS iteration evaluates more candidates than an HS iteration, iteration curves describe algorithmic progress, not equal work. CPU-time and wall-time curves provide the complementary computational-efficiency comparison.

**G-Set and SNAP/DIMACS10 (protocol v7):**

- GW, HS, CHS, PHS32 and PHS96 stop after **10 consecutive native iterations without incumbent improvement**.
- KMeansNM stops when its labels reach a fixed point.
- Maximum native iterations: **500,000**.
- Wall-clock time is recorded for computational-efficiency analysis but does not determine scientific stopping.
- An external job timeout or VM shutdown interrupts the run; it does not produce a completed trajectory or a publishable graph bundle.

This iteration-only rule prevents machine speed and VM scheduling from changing the scientific stopping point. The stop is checked at completed native-iteration boundaries; actual wall time and CPU time remain fully recorded.
**Native BiqMac Max-Cut:**

- Maximum active algorithm wall time: **300 seconds per graph/seed/method**.
- Each method/seed stops immediately when its incumbent reaches that graph's published BiqMac optimum within the row-specific absolute tolerance (default 1e-6).
- Only the matching method/seed stops; all other methods and seeds continue.
- KMeansNM may stop earlier at a fixed point.
- A published optimum hit is recorded as published_optimum_reached, not as an independently audited mathematical certificate. A cut exceeding the target beyond tolerance is a hard reference/objective mismatch.

All methods accept a new incumbent only when the cut improves by more than `1e-8`. The best partition is retained independently of the current candidate state. The final partition is rescored independently on the original graph.

## 6. Timing semantics

The implementation records separate, non-additive measurements:

- **CPU-seconds:** `time.process_time_ns()` deltas. This is process-wide CPU consumption and includes all threads in this process, including the PHS candidate worker pool. It excludes GPU execution and does not include independent child processes.
- **Wall-clock seconds:** `time.perf_counter_ns()` deltas. This is real elapsed time.
- **EVA GPU device seconds:** CUDA-event elapsed time around the device work enqueued during EVA color updates. It is not added to CPU time because host and device work may overlap.
- **Per-iteration CPU/wall time:** measured directly around candidate generation and the complete native iteration.
- **Cumulative CPU/wall time:** includes inter-iteration orchestration and telemetry gaps, but excludes JIT warm-up, checkpoint I/O and resume downtime.

Consequently, the sum of per-iteration durations can be lower than the cumulative active algorithm time. This is expected and verified; the two quantities must not be forced to match. Each receipt reports both sums and cumulative totals. The resource monitor also records system-wide GPU utilization and VRAM samples; these are not per-process attribution.

## 7. Benchmarks and input handling

The graph files are not bundled in this source archive. Fetch them explicitly:

```bash
hyperplane-sweep fetch --benchmark gset --graphs all
hyperplane-sweep fetch --benchmark snap_dimacs10 --graphs all
hyperplane-sweep fetch --benchmark biqmac
```

- **G-Set:** 71 pinned graph identities; raw files are checked against pinned Git blob SHA-1 values.
- **SNAP/DIMACS10:** 15 graph identities; MatrixMarket files are downloaded and checked against manifest dimensions, with raw and canonical SHA-256 recorded. EVA rank is exactly 100.
- **BiqMac:** 178 native weighted Max-Cut instances. The native Mac archive is used, not the Biq QUBO formulation. Signed and real-valued edge weights are retained. The archive audit verifies members and parsing; it does not certify optimum values.

Reference values retain distinct classifications: certified optimum, published optimum, best-known feasible, unavailable or unverified. A BiqMac published optimum can trigger only the separate published_optimum_reached stop reason; it is never labelled as an independently audited certificate. G-Set and SNAP references are descriptive and do not trigger early stopping.

## 8. Results, provenance and verification

Each campaign records:

- `experiment_manifest.json`, `protocol.yaml` and `dataset_manifest.json` (plus frozen `dataset_registry.csv` and `reference_registry.csv` snapshots): exact protocol/configuration/source identity, selected graph records, source URLs, raw hashes and registry checksums;
- `hardware.json` / `hardware_final.json`: CPU model, core counts, RAM, GPU/VRAM, driver, platform and storage inventory;
- `environment.json` and `environment-lock.txt`: Python/dependency versions, exact `pip freeze`, BLAS/threadpool details, Git state and source fingerprint;
- `resource_usage.json`: sampled peak process RSS, system memory availability, CPU utilization, system-wide NVIDIA GPU utilization and VRAM observations;
- `events.jsonl` plus SHA-256 sidecar: append-only campaign/graph/EVA/seed/method lifecycle events;
- per graph in a local run directory: raw/canonical graph hashes, EVA factor/checkpoint, convergence diagnostics, per-sweep wall/CPU/CUDA-event device timing and trajectory; published bundles retain the factor hash/receipt and EVA sweep trace, but exclude factor arrays/checkpoints;
- per seed: explicit ID (`seed-000` through `seed-030`), RNG entropy, initial normal/partition hashes and method execution order;
- per method: per-iteration candidate/incumbent scores, direction/assignment/interval counts, direct iteration and cumulative CPU/wall times, stagnation, partition hashes, best partition and checksummed receipt;
- `artifact_manifest.json`: byte sizes and SHA-256 hashes for immutable raw artifacts;
- `verification.json`: independent factor/objective/feasibility, seed reconstruction, final cut, trace, artifact and coverage audit;
- `reports/`: regenerable CSV and JSON summaries derived from saved receipts, including CPU-seconds and wall-seconds separately.

NVIDIA VRAM sampling is system-wide `nvidia-smi` telemetry and may include other processes; it is not guaranteed per-process attribution. Published graph bundles use ordinary Git blobs, including packed initial/final partitions and compressed trajectories. EVA factors and active checkpoints remain worker-local. Git LFS is forbidden for `results/`, and the publisher chunks oversized files into 40 MiB parts and rejects any residual blob above 90 MiB. Never store credentials or secrets in result bundles.

Use the inspection commands:

```bash
hyperplane-sweep hardware
hyperplane-sweep status --run-dir results/gset/experiment002
hyperplane-sweep verify --run-dir results/gset/experiment001
# Replay selected seeds to recompute candidate/incumbent trajectories
hyperplane-sweep verify --run-dir results/gset/experiment001 --replay-seeds 0,15,30
# Full deterministic replay (potentially as expensive as the original rounding run)
hyperplane-sweep verify --run-dir results/gset/experiment001 --replay
hyperplane-sweep report --run-dir results/gset/experiment001
```

A partial run may be summarized descriptively, but inferential analysis must not treat incomplete cohorts as complete. The verifier independently recomputes Max-Cut scores from the original graph and saved final partitions. Optional replay regenerates all candidate partitions and scores up to the recorded native iteration count and compares their hashes and traces. Time measurements are not expected to match during replay. The verifier checks direct per-iteration timing intervals, cumulative timing bounds, monotone counters/incumbents, both stagnation thresholds, event log and immutable artifact inventory.

## 9. Software validation and release status

Run the test suite with compiled Numba enabled:

```bash
PYTHONPATH=src NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

The v0.8.0 test suite was not executed during packaging; the validation receipt in `provenance/VALIDATION.md` explicitly records this. The current deterministic feature branch has since passed 80 automated tests and source compilation (Actions run [52444247179](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52444247179)). This is software validation only; it does not establish eight-VM concurrency on GitHub, full benchmark validity, physical-GPU parity, Windows reproduction or global optimality. The outstanding items are listed in [`docs/RELEASE_GATES.md`](docs/RELEASE_GATES.md).

## 10. Repository map

| Location | Purpose |
|---|---|
| `src/hyperplane_sweep/eva/` | EVA solver, convergence audit and CUDA production backend (CPU kernel for isolated tests) |
| `src/hyperplane_sweep/rounding/` | Six rounding methods and stopping policies |
| `src/hyperplane_sweep/benchmarks/` | Dataset registry, graph runner, persistence, verification and reporting |
| `src/hyperplane_sweep/execution/` | Local campaign runner, eight-VM worker, immutable GitHub publisher and published-result verifier |
| `src/hyperplane_sweep/provenance/` | Hardware/software inventory and resource monitoring |
| `configs/protocol.yaml` | Sole active experiment protocol |
| `configs/datasets/` | Benchmark graph manifests |
| `experiments/` | Sequentially numbered and named experimental records; see [`experiments/README.md`](experiments/README.md) |
| `results/` | Immutable, verified graph-level campaign outputs |
| `docs/` | Algorithms, protocol, reproduction, schema, verification contract and release gates |
| `provenance/` | Current release validation receipt and source integrity manifest |

## 11. Algorithm references and source attribution

- M. X. Goemans and D. P. Williamson, “Improved Approximation Algorithms for Maximum Cut and Satisfiability Problems Using Semidefinite Programming,” *Journal of the ACM*, 42(6), 1995.
- Rodríguez-Fernández et al., *Computation* 8(3), 75 (2020), DOI: [10.3390/computation8030075](https://doi.org/10.3390/computation8030075), for KMeansNM attribution.
- Implementation attribution and relevant scholarly references are maintained in [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md). The repository tree contains no development-history snapshots or superseded package inventories.

Before modifying the algorithms or protocol, read [`AGENTS.md`](AGENTS.md), [`HANDOFF.md`](HANDOFF.md), [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md), [`docs/EXPERIMENTAL_PROTOCOL.md`](docs/EXPERIMENTAL_PROTOCOL.md), [`docs/REPRODUCIBILITY_AND_VERIFICATION.md`](docs/REPRODUCIBILITY_AND_VERIFICATION.md) and [`docs/RELEASE_GATES.md`](docs/RELEASE_GATES.md).


## BiqMac published-optimum stopping (separate policy; excluded from current campaign)

The BiqMac reference registry at data/benchmarks/references/biqmac-reference-values.csv contains 178 values transcribed from the official Biq Mac Library Tables 6–10. Before a campaign, the registry loader requires exact agreement between all 178 archive filenames, family labels and vertex counts.

For each graph, each method and each seed, the rounding runner checks the incumbent against the published optimum after initialization and after every completed native iteration. Reaching the target stops only that one method/seed trajectory; all other methods and seeds continue. If it is not reached, the trajectory stops at 300 active wall-clock seconds. KMeansNM retains its fixed-point stop.

The stop reason is published_optimum_reached, not certified_optimum: a published value is a benchmark target, not an independently generated proof. A cut above the target by more than the absolute tolerance (1e-6) is a hard reference/objective mismatch. G-Set and SNAP references remain descriptive and never trigger early stopping. See data/benchmarks/references/README.md and docs/EXPERIMENTAL_PROTOCOL.md.


### PCAG103A-02 G-Set pilot

The first integration pilot is orchestrated by `.github/workflows/gset-pcag103a02-pilot.yml`. It is restricted to G-Set G1, seed ID 0 and all six rounding methods. The physical-GPU job requires manual dispatch or the explicit commit-message token `[run-gset-pilot]`; pull requests run CPU validation only. It does not fetch, solve or publish BiqMac. The existing BiqMac pilot workflow is disabled for this campaign.

**Windows environment requirement:** PCAG103A-02 is not an administrator. Provision the user environment via the main-branch provisioning workflow first; the pilot installs only the pinned local package without resolving dependencies. The workflow uses the existing user-level Conda environment `hyperplane-sweep`, locates it through `scripts/find-conda.bat`, and runs every Python/project command through `conda run`. It does not use `actions/setup-python`, system Python or system-wide pip on the PCAG runner. The runner provides Windows PowerShell 5.1, so workflow steps use `shell: powershell`. CUDA runtime/toolkit libraries are installed inside the same Conda environment using `environment.pcag103a13.yml`; the NVIDIA driver must already be installed at system level.

The pilot records an immutable source receipt (commit/tree SHA and protocol, Conda, pip and hardware hashes) without requiring a remote Git tag. It registers the existing Conda `Library/bin` and related DLL directories in each Python process before importing Numba CUDA. It requires a physical NVIDIA GPU, 32 available logical CPUs, `NUMBA_NUM_THREADS=32` and `OPENBLAS_NUM_THREADS=1`. If the CUDA preflight fails, no graph execution is permitted.

The worker uses an eight-worker campaign identity and worker index 0, solves EVA once at the prescribed G-Set rank, runs all six methods for seed 0, independently verifies the result, and publishes one complete graph bundle atomically to `main` under `results/gset/experiment003/graphs/G1/`. The workflow fetches the published bundle back and verifies its artifact checksums, then re-solves EVA and replays the six methods. The pilot is an infrastructure/reproducibility test, not the definitive 31-seed cohort.

The failed experiment001 campaign manifest and its artifact are retained; the corrected integration pilot uses experiment003. After this pilot passes, the full G-Set campaign uses `experiment002` and all 71 graphs with seed IDs 0–30. SNAP uses its own benchmark-scoped campaign. No BiqMac experiment is authorized by this workflow.


## Simple graph-selection entry point (G-Set/SNAP)

Once the G1 pilot and the applicable production release gates pass, use a clean checkout of the same pinned source commit on every VM. Install Miniforge3 for the runner's Windows user, then run `install.bat` once from the repository. It uses the Conda-managed CUDA 13.2 recipe, not the PyPI CUDA extra. The recipe is not yet an exact cross-machine lock; match the validated reference environment before production.

```powershell
conda activate hyperplane-sweep
python program.py --list
python program.py -G1 -G2 --dry-run
python program.py -G1 -G2
python program.py --snap amazon dblp youtube
python program.py --snap all
```

The wrapper selects an explicit subset of the full benchmark campaign using the existing worker recovery/subset API. G-Set always uses experiment002; SNAP/DIMACS10 always uses experiment001. Every invocation retains the full registry in the campaign identity, all 31 seeds, all six methods, 32 threads, CUDA-only EVA and the original eight logical partitions. Selection and host placement do not change the scientific identity. The graph-specific worker ID stays stable even if the order or batch of requested graphs changes. Do not assign the same unfinished graph to two active hosts. The local root is outside the checkout; one wrapper process per VM is enforced by a local lock. A graph is skipped only after the remote completion and checksums verify; otherwise it resumes from its local checkpoint or starts anew. Every complete graph is pushed independently to main. The source checkout must stay clean and Git must already have repository Contents write authentication (Actions checkout token or configured credential helper). No GitHub browser sign-in is required for Actions jobs. Do not run production graph commands until the pilot and host/reference-environment validation pass. BiqMac is deliberately unsupported by this entry point.

The owner excluded VM 13 from new experiments. The seven other original runners passed standalone physical CUDA kernel validation. Three new runners are pending identification/provisioning. The eight logical worker partitions remain unchanged. The strict static eight-host preflight is manual while the pool is being updated.

## Current G-Set protocol v8 — owner-approved

The G1–G10 seed-0 integration completed on all ten VMs, including G4 recovery, run 52478228417. The new trial is experiment005: 31 paired seeds 0–30, patience 100, cap 1,000 native iterations, fixed-point early stop where implemented. EVA and numerical kernels unchanged. SNAP retains v7 stopping parameters (10 / 500000); no SNAP/BiqMac execution. Results publish to experiments/gset/iterations1000-patience100-seeds31/Gi/; previous experiment004 remains immutable. No full 71-graph run has been authorized in this step. Per-graph environment locks are retained; do not claim homogeneous cross-machine reproducibility until exact shared locks match. See the trial README.


## G-Set v9: extend the same graph result

Owner approved removing GW patience and preserving compact terminal state. GW now executes exactly its cumulative iteration ceiling (unless externally interrupted; no reference-optimum stop for G-Set). HS/CHS/PHS32/PHS96 retain iteration patience; KMeansNM retains fixed-point stopping as well as the iteration ceiling and patience. SNAP/BiqMac numerical stopping is unchanged. No numerical kernels, EVA rank, or seeds changed.

The current v8 graph directories under `experiments/gset/iterations1000-patience100-seeds31/Gi/` remain the canonical locations even after an extension; the folder name describes the initial budget only. Actual current budgets are in each graph's identity/receipt. One exact EVA factor is stored at `eva/factor.npy` for new G-Set bundles. The existing receipt.json contains the best hyperplane, PCG64 states, previous-improvement flag, and packed current labels for KMeansNM. The original trajectory.npz supplies the best partition, counters and history; no second trajectory copy is published.

On the original VM, in the existing user-owned Conda environment, use a clean checkout of the recorded v9 source commit (the initial v8-to-v9 migration uses the approved new v9 commit). Keep the original exact package lock, hardware and 32-thread settings:

```powershell
$env:NUMBA_NUM_THREADS="32"
$env:OPENBLAS_NUM_THREADS="1"
$env:CONDA_DLL_SEARCH_MODIFICATION_ENABLE="1"
$env:PYTHONDONTWRITEBYTECODE="1"
hyperplane-sweep extend-gset --graph G1 --max-iterations 10000 --patience 1000 --local-root "$env:LOCALAPPDATA/Hyperplane-Sweep/runs"
```

For the existing v8 results only, terminal states were not saved. Add `--reconstruct-legacy` once to authorize exact prefix replay. The original VM factor is reused if available (or supply `--factor-file`); otherwise EVA is recovered and must match the original SHA-256 exactly. Every reconstructed prefix must match original scientific observations and partition bytes. Original timings are retained; reconstruction overhead is recorded separately. To remove GW patience without increasing the current 1,000-iteration ceiling, use `--max-iterations 1000 --patience 100 --reconstruct-legacy` on the v8 result. No old jobs may still be running for that graph.

For v9 results, no prefix replay or EVA solve is needed. Extend only trajectories whose former stopping reason is superseded; converged partitions remain unchanged. Budgets cannot decrease. Increasing only the ceiling does not reopen non-GW patience-stopped trajectories if patience is unchanged. GW always uses the full ceiling. `--verify-only` computes and checks an extension without publishing it. Each verified extension replaces the existing graph bundle and its provenance receipt in one normal Git commit, guarded by compare-and-swap on the exact parent graph and receipt objects. Unrelated results remain untouched; Git retains previous generations. Never force-push or overwrite a different parent. Fresh v9 graph jobs use experiment006; the descriptive path is unchanged. Original in-flight v8 jobs are not altered. Do not mix partial v8/v9 graphs in inference; compare only after matching budgets and policies are verified. No automatic numerical launch is authorized by this implementation change.

## Owner-approved full benchmark campaign (experiment007, v10)

Execute all 71 G-Set and 15 SNAP/DIMACS10 graphs, 31 paired seeds, ten physical VMs. Common stopping: cap 1000, patience 100 except GW (no patience), KMeansNM fixed point. SNAP rank 100, G-Set prescribed rank. This supersedes the old eight-VM aggregate admission procedure only for experiment007, using a common exact stable hardware/software reference checked independently on every participating host; never admit mismatched runtimes. Retain older results, migrate completed v8 G-Set graphs in place, preserve failed evidence, no BiqMac or VM13. See docs/FULL_CAMPAIGN.md and the frozen assignment/reference files. Do not start another numerical cohort or merge without authorization.
