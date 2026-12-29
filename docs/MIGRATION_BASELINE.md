# Migration baseline — preserve, do not rewrite

Owner clarified that Hyperplane-Sweep should be a cleaned organization of the working maxkcut implementation rather than an independent numerical reimplementation. Historical maxkcut is read-only. Prioritize exact source reuse, small orchestration adapters and differential tests against archived runs. Do not replace numerical kernels or alter frozen v7 parameters just to make execution easier.

## Input preservation

The original repository at a7fbce621ef440f19b0f0a77eb07e7dce95d71e0 contains 71 G-Set files totaling 11,056,178 bytes. Every old Git blob SHA-1 matches the existing new registry. Preserve bytes at the current runtime path data/cache/gset/, with no newline conversion, plus a SHA-256 manifest. The workflow on main imports the data to main and the active experimental branch; no numerical jobs are dispatched. SNAP/DIMACS10 requires separate immutable archive storage and verified checksums; it is not present in the old data/ directory.

## Successful historical baseline

- [Original data](https://github.com/heri-espino/maxkcut/tree/a7fbce621ef440f19b0f0a77eb07e7dce95d71e0/data)
- [E038 refined results](https://github.com/heri-espino/maxkcut/tree/a7fbce621ef440f19b0f0a77eb07e7dce95d71e0/results/gset/experiment038-patience300/full/refined)
- [Fresh EVA G1–G10 six-method run](https://github.com/heri-espino/maxkcut/tree/a7fbce621ef440f19b0f0a77eb07e7dce95d71e0/results/gset/experiment038-patience300/full/refined/parallel-hs96-fresh-eva/run-48864513493-1): coverage.json confirms 30 starts for all ten graphs; common newly solved factor per graph.
- E038 patience workflow used existing maxkcut Conda and reused the archived E037 factor inputs. Parallel extension likewise read archived factors and used existing scripts. E058 SNAP rank100 uses experiment058_snap_rank100.py and experiment058_rounding.py, isolated Conda and explicit tests. Use these as source-level baselines; do not claim equivalence until tested. Historical E038 patience300/30 starts differs from v7 patience10/31 starts.

## Current evidence

Ten eligible runners passed Git and physical CUDA provisioning (52473304747); 13 excluded. Pilot experiment003 run [52474591330](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52474591330), [artifact 18124872324](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52474591330/artifacts/18124872324): G1 EVA converged after 145 sweeps, relaxation 12083.183040433054, all six seed-0 trajectories completed. Independent verification failed only on nonmonotone cumulative GPU timing and mismatch between per-sweep sum and cumulative GPU timing. Sum of measured sweep device times 1313670761 ns, recorded terminal cumulative 5653504 ns. Preserve this failed evidence and campaign manifest, do not label the graph independently verified or published. Next diagnose cumulative timing; no need to reengineer EVA/rounding. Compare the actual old and current source, then choose minimal preservation/refactor steps, including numerical replay and durable publication. Do not launch definitive experiments until owner authorization and release gates.
