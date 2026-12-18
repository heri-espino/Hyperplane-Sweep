# EVA solver validation

Status: planned, not executed as a definitive experiment.

Question: Validate numerical correctness, CPU/CUDA/hybrid agreement and checkpoint recovery.

See `configs/paper-v1.draft.yaml`. Freeze a dedicated configuration and document software, graph identities, seeds, resource class, stop policies and output schema before main execution. Reproduce CPU development smoke using `python reproduce.py --profile smoke`. Production execution is deliberately gated.

Results: none yet. Next: complete release gates.
