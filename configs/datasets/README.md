# Dataset manifests

G-set: 71 pinned graph names and Git blob SHA-1 values from the pinned source revision; raw files not downloaded here. `python scripts/fetch_gset.py` fetches them and verifies the raw Git blob identity. Freeze canonical graph SHA-256 after parsing. `python scripts/fetch_reference_table.py` fetches the pinned 71-row reference table. Both need internet access and were not executed in the packaging environment. SNAP/DIMACS10: 15 pinned benchmark identities and reference cuts; raw checksums and exact matrix preprocessing still pending. Adaptive has no verified reference. References are reported feasible cuts, not automatically certified optima. Do not freeze until all inputs are verified.

The SNAP manifest has an explicit `eva_rank` field of 100; all sensitivity ranks belong to separate protocols.
