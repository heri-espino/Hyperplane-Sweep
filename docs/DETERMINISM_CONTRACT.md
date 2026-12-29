# Determinism and reproducibility contract

**Applies to:** G-Set and SNAP/DIMACS10 campaigns under
`hyperplane-sweep-protocol-v8` (v7 archived at its original source SHA).

BiqMac is explicitly outside the current G-Set/SNAP pilot and is not fetched,
solved, or published by its workflow.

## 1. Terminology and claim levels

- **Determinism:** fixed inputs, code, random streams and numerical execution
  produce the same computational trajectory.
- **Bitwise reproducibility:** corresponding numerical arrays and serialized
  artifacts have identical bytes and SHA-256 hashes.
- **Numerical reproducibility:** objective values, feasibility residuals and
  cut scores agree within predeclared tolerances, even if floating-point bytes
  differ.
- **Replicability:** an independent execution reproduces the scientific
  conclusions under the same declared protocol.

The campaign aims for bitwise replay on the same pinned source, software
environment, GPU model, compute capability, driver and CUDA runtime. It does
not claim bitwise equality across different GPU architectures or driver/compiler
stacks. Cross-device comparisons must report numerical agreement separately.

## 2. Frozen scientific inputs

Every campaign binds:

1. Exact source Git commit and source fingerprint.
2. Exact bytes and SHA-256 of `configs/protocol.yaml`.
3. Frozen benchmark registry and its SHA-256.
4. Original graph bytes, source provenance, raw SHA-256 and canonical weighted
   CSR SHA-256.
5. Parser, edge orientation, duplicate-edge, self-loop and weight semantics.
6. Benchmark-specific EVA rank, factor dtype and accumulation dtype.
7. Seed IDs, master seed, stream IDs and stable method codes.
8. Six rounding methods and their native iteration definitions.
9. CPU worker count, BLAS thread count, stopping rules and checkpoint policy.
10. Exact software package inventories and hardware fingerprint.

A scientific setting change requires a new protocol version and a new
sequential campaign ID. Workers with a different campaign identity must refuse
to join an existing campaign.

## 3. Random-number contract

The master seed is **2026**. The canonical public rounding seed IDs are
**0 through 30**. The pilot uses only seed ID **0**, without redefining the
31-seed protocol.

All streams use NumPy PCG64 and SeedSequence with the stable entropy tuple:

```text
(master_seed, dataset_id, graph_id, factor_start, seed_id, stream_id, method_code)
```

Python's process-randomized `hash()` is forbidden. EVA factor initialization,
paired rounding initialization, proposal directions, fallback directions and
method order use distinct documented streams. Every method for a given
graph/seed receives the same initial normal and initial partition. Proposal and
fallback streams are method-specific. PHS candidates are consumed in proposal
order; the earliest strict improvement wins ties.

## 4. EVA determinism

Production EVA is physical-NVIDIA-CUDA-only; CPU EVA, CUDA simulation,
automatic fallback, hybrid execution, rank reduction and precision reduction
are forbidden.

- One EVA factor is solved per graph and shared by all six methods and seeds.
- G-Set rank is `min(n, ceil(sqrt(2*(n+1))) )`.
- SNAP/DIMACS10 rank is exactly 100.
- Factor storage is float32; local-field and objective accumulation are
  float64.
- Greedy coloring is deterministic and stable; color classes execute in
  increasing color order.
- Rows within one color class are independent. The CUDA update uses a fixed
  per-row reduction tree and no floating-point atomics.
- EVA convergence requires all existing objective-window, angular-movement,
  unit-norm and stationarity criteria. A sweep cap or interruption is not
  convergence.

The exact factor hash and per-sweep trajectory are retained in the graph
bundle's receipts. The factor array remains worker-local; the exact source,
environment and hardware lock permit an independent re-solve.

## 5. Deterministic rounding and stopping

The fixed method set is GW, KMeansNM, HS, CHS, PHS32 and PHS96.

- CPU candidate workers: exactly 32.
- BLAS threads: exactly 1.
- PHS32: one batch of 32 candidates.
- PHS96: one batch of 96 candidates in three waves of 32.
- Candidate results are reduced in proposal order, not thread-completion order.
- All methods share the same seed-specific initial partition.

For G-Set v8, patience is **100 consecutive native iterations without incumbent improvement**, with a fixed ceiling of **1,000**. SNAP/DIMACS10 retains patience 10 and ceiling 500,000. KMeansNM additionally stops when its labels reach a fixed point.
- Wall-clock time is measured for reporting, but it does not decide scientific
  stopping. A GitHub Actions timeout or VM shutdown interrupts an execution;
  it does not turn a partial trajectory into a completed result.

This removes machine speed, CPU load and elapsed-time scheduling from the
scientific stopping rule. Replay is performed to the recorded native iteration
count and compares candidate/incumbent partition hashes, cuts and counters.

## 6. Homogeneous hardware and software lock

All workers in one campaign must match the campaign's hardware and software
fingerprints. The shared campaign identity includes both fingerprints, so a
worker with a different numerical environment cannot silently join.

The hardware fingerprint includes the platform, CPU model/core counts, total
memory, GPU name, GPU memory/driver information and CUDA compute capability.
The environment fingerprint includes the Python version, platform, installed
distribution inventory, pip freeze hash, explicit Conda package-lock hash,
runtime versions, project-file hashes and source fingerprint.

Every graph bundle contains:

- `environment.json` with package/runtime provenance;
- `environment-lock.txt` with the pip freeze inventory;
- `conda-explicit-lock.txt` with Conda's explicit package URLs/builds;
- `hardware.json` and final hardware inventory;
- protocol/source/graph hashes and EVA/rounding receipts.

Windows production runs must use the existing user-owned Conda environment.
Every Python and CLI command runs through `conda run`; no system Python,
global pip, administrator installation or system-driver modification is
permitted. The Conda DLL search directories are registered in each Python
process before CUDA extension imports.

If a VM differs in GPU model, compute capability, driver, Conda lock, Python
packages or relevant hardware fingerprint, it must not join that campaign.
Resolve the environment mismatch or create a separately identified campaign.
Do not weaken the fingerprint comparison to make a heterogeneous worker pass.

## 7. Eight-VM graph assignment

The selected graph registry order is frozen by its checksum. For zero-based
registry position (j), worker (i) receives the graph when:

[
j mod 8 = i,qquad iin{0,ldots,7}.
]

Each graph is completed end-to-end by one VM: input verification, one EVA solve,
all selected seeds, all six methods, local independent verification, then
publication. Graphs are never split between VMs.

For the current G-Set registry:

- G1 is registry position 0 and belongs to worker index 0 (PCAG103A-13).
- G31 is registry position 30 and belongs to worker index 6 (for example,
  PCAG103A-15).

All eight workers use the same source commit, campaign ID, protocol, graph
selection, seed IDs, master seed, hardware/software fingerprint, method set,
32 CPU workers and publication target. Only worker ID and worker index differ.

## 8. Atomic publication and recovery

The durable source of truth is the repository's `main` branch. A graph is
published only after its entire result bundle passes local independent
verification. The publisher then:

1. Stages the complete graph bundle, including `artifact_manifest.json` and
   `COMPLETED.json`.
2. Creates one ordinary-Git commit for that graph.
3. Pushes without force, retrying non-fast-forward races safely.
4. Fetches the commit back from `main`.
5. Verifies every published artifact size and SHA-256.
6. Marks the graph remotely complete only after remote verification passes.

Completed graph paths are immutable. No partial graph is marked complete.
EVA factors and active checkpoints remain local; final partitions, traces,
receipts, factor hashes, environment/hardware provenance and checksums are
published. Git LFS is forbidden.

A normal shutdown resumes from local atomic checkpoints. If the VM's local
storage is erased, previously published graphs are skipped and the unfinished
graph must restart from EVA. A locally complete graph whose push failed remains
available for publication retry. Reassign an unfinished graph only after the
original worker is confirmed stopped.

## 9. Pilot and campaign identifiers

- `experiment001`: PCAG103A-13, G-Set G1, seed ID 0, six methods; this is an
  infrastructure/reproducibility pilot, not the full inferential cohort.
- The full G-Set campaign receives the next sequential experiment ID and uses
  all 71 graphs and seed IDs 0–30 across eight VMs.
- SNAP/DIMACS10 receives its own benchmark-scoped sequential campaign ID and
  uses rank 100.

Do not mix the one-seed pilot with the full 31-seed cohort in statistical
analysis. Do not reuse an experiment ID with a different graph selection,
seed cohort, source, protocol, hardware or software identity.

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
