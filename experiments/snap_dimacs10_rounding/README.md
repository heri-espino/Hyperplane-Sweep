# SNAP/DIMACS10 rounding benchmark

Status: planned, not executed as a definitive experiment.

Question: Compare six methods on 15 large graphs, 48 matched starts each, with fixed EVA rank 100. The historical E058 one-start pilot and proposed 30-start extension are distinct; see `../../provenance/E058_RANK100.md`.

See `configs/paper-v1.draft.yaml`. Freeze a dedicated configuration and document software, graph identities, seeds, resource class, stop policies and output schema before main execution. Reproduce CPU development smoke using `python reproduce.py --profile smoke`. Production execution is deliberately gated.

Results: none yet. Next: complete release gates.
