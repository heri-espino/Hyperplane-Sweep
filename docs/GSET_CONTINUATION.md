# G-Set continuation and GW stopping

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

## Validation and Windows I/O recovery

The initial implementation commit 6b41a8b0f9f53315a5e0fda7788cb0b19a548c50 passed 102 CPU tests in Actions run 52483136749 (36.63 s), including deterministic split-run equivalence for all six methods, GW cap-only stopping and legacy prefix reconstruction. Two older v8 jobs (G2 and G10, run 52480294913) stopped on WinError 5 during atomic replacement of resume.json. Adapt the bounded same-temp-file retry pattern from maxkcut/scripts/experiment025-windows-io-guard.py, without replacing the global os.replace or changing numerical operations. Add compare-and-swap publication regression with an unrelated intervening commit and rejection of stale parents. Failed extension staging is retained locally for inspection; an interrupted extension transaction is not yet automatically resumed from its staging directory. No physical v9 extension has been executed. Leave running/published v8 jobs untouched and do not dispatch a migration automatically.
