# Reproduction guide

## 1. Install on a physical NVIDIA VM

Run production campaigns from a clean Git clone, not an extracted ZIP, because distributed workers publish through the configured Git remote.

```powershell
git clone https://github.com/heri-espino/Hyperplane-Sweep.git
cd Hyperplane-Sweep
.\install.bat
```

The installer creates the Conda environment and installs the CUDA extra. It does not install an NVIDIA driver. Verify the driver and physical device:

```powershell
nvidia-smi
hyperplane-sweep hardware
python -c "from numba import cuda; print(cuda.is_available(), cuda.config.ENABLE_CUDASIM)"
```

Production execution requires `cuda.is_available() == True` and `ENABLE_CUDASIM == 0`. The program initializes the CUDA context and performs a device-level preflight before fetching data or creating run output. Every graph then receives a rank-specific VRAM preflight. If CUDA is unavailable, simulator-only, cannot initialize, or cannot fit the graph/factor/workspace plus safety reserve, the program aborts. There is no CPU EVA fallback, automatic backend selection, hybrid EVA, rank reduction or precision reduction.

The CPU is used for parallel rounding, graph loading, objective/score auditing and independent verification. The CPU EVA kernel is available only to low-level tests/development and cannot be selected by production CLI commands.

## 2. Install and run software tests

```powershell
python -m pip install -e ".[cuda,test,analysis]"
$env:NUMBA_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
python -m pytest -q
```

The test suite may run low-level CPU reference tests and CUDA simulator kernel tests. Those tests do not replace physical-GPU validation.

## 3. Canonical scientific protocol

`configs/protocol.yaml` is the only active protocol. The visible rounding seed IDs are exactly `0,1,2,...,30`; master seed 2026 is a separate PCG64 `SeedSequence` root. One EVA factor is solved per graph. G-Set and native BiqMac use `min(n, ceil(sqrt(2*(n+1))))`; SNAP/DIMACS10 uses exactly rank 100. All six methods share each seed's initial normal and partition.

A graph is processed as one unit: verify/load graph, solve and audit EVA, execute all six methods for every requested seed, independently verify the graph result, and publish one graph bundle. A failed/nonconverged EVA solve does not launch rounding.

## 4. One-graph integration run

After physical GPU validation and input installation:

```powershell
hyperplane-sweep fetch --benchmark gset --graphs G1
hyperplane-sweep run --benchmark gset --graphs G1 --seeds 1
```

For the complete 31-seed cohort, omit `--seeds`. The default seed IDs are `0..30`. `--dry-run` inspects the planned campaign without requiring a GPU and never starts an experiment:

```powershell
hyperplane-sweep run --benchmark gset --graphs G1 --dry-run
```

There is no `--backend` or `--require-cuda` option. CUDA is mandatory by protocol.

## 5. Freeze the distributed campaign

Commit and tag the exact source/protocol before starting workers. Check out that tag on all six VMs and verify `git status --short` is empty. All VMs must use the same campaign ID, benchmark, graph selection, seed IDs, master seed, thread count, CUDA policy, publication repository/branch and source commit. Only worker ID and worker index differ.

Configure GitHub write authentication using Git Credential Manager, GitHub CLI or SSH. Never put tokens in command-line URLs, YAML, source code or result bundles.

## 6. Six-VM commands

Worker indices are `0..5`. Assignment is deterministic round-robin in registry order. Example VM 01:

```powershell
hyperplane-sweep worker --benchmark gset --campaign-id experiment001 `
  --graphs all --worker-id vm01 --worker-index 0 `
  --worker-count 6 --max-graphs 3 --fetch-missing
```

The other five VMs use worker indices 1 through 5 and unique stable worker IDs. Keep every other campaign option identical. `--max-graphs 3` limits newly published graphs during this invocation; it does not alter the worker's static shard.

For SNAP or BiqMac, all six workers use the same campaign ID and options, changing only the benchmark and worker index:

```powershell
hyperplane-sweep worker --benchmark snap_dimacs10 --campaign-id experiment001 `
  --graphs all --worker-id vm01 --worker-index 0 `
  --worker-count 6 --max-graphs 3 --fetch-missing

hyperplane-sweep worker --benchmark biqmac --campaign-id experiment001 `
  --graphs all --worker-id vm01 --worker-index 0 `
  --worker-count 6 --max-graphs 3 --fetch-missing
```

Choose a common CPU thread count supported by all six VMs, set `NUMBA_NUM_THREADS` to at least that value, and pass the same `--threads N` to all workers. Enable Windows Time/NTP on all workers and inspect `w32tm /query /status`. Process durations use monotonic clocks; graph calendar time spanning shutdowns uses UTC timestamps.

## 7. Shutdown, resume and full reset

- Ordinary VM shutdown: local EVA/rounding checkpoints remain and the same worker command resumes the unfinished graph.
- Full VM-local storage reset: the worker checks GitHub completion markers, skips every graph already published and recomputes unfinished graphs from EVA. Unpublished partial work is not recoverable after its only local checkpoint is erased.
- GitHub publication failure: the locally verified graph remains available; rerunning the worker retries publication without repeating completed local trajectories.
- Lost worker: reassign unfinished graphs only after confirming the original worker is stopped. Keep the campaign selection/identity unchanged and use `--reassign-graphs`.

A graph is durable only after its atomic commit has been pushed, fetched back and verified against the artifact SHA-256 manifest. Git LFS is forbidden. EVA factors and active checkpoints remain on the VM; published factor hashes and convergence receipts permit a verifier to solve EVA again.

## 8. Monitor and independently verify

```powershell
hyperplane-sweep remote-status --benchmark gset --campaign-id experiment001 --graphs all
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment001 --graph G1
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment001 --graph G1 --recompute-eva
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment001 --graph G1 --replay
```

Basic verification rescales every published final partition against the original graph and validates bundle checksums and receipts. `--recompute-eva` and `--replay` require a physical CUDA GPU. Full replay should use the exact source commit recorded in the campaign manifest; bitwise equality across different GPU models is not promised.

See `docs/DISTRIBUTED_EXECUTION.md`, `docs/REPRODUCIBILITY_AND_VERIFICATION.md`, `docs/EXPERIMENT_SCHEMA.md` and `docs/RELEASE_GATES.md` for the complete contracts.
