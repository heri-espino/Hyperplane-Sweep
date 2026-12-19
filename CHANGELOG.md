# Changelog

## 0.1.0

- Separate EVA, rounding, and benchmark orchestration. Include candidate CPU, CUDA, and hybrid paths, smoke execution, and basic analysis.
- Organize the draft protocol around nine descriptively named experiments, including the native Biq Mac Max-Cut benchmark and its catalog audit tooling.
- Use prescribed rank for G-set and rank 100 for SNAP/DIMACS10. Support an explicit solver rank and enforce benchmark rank policy in named graph runs.
- Use 48 paired starts for G-set and SNAP/DIMACS10 with master seed 2026, distinct graph and start streams, and shared method initializations. Derive dry-run counts from the draft YAML and verify shared initial-normal and partition hashes.
- Include graph-level exact conditional signed-rank inference with Holm adjustment, median plots, and triangular significance plots.
- Pin the legacy provenance and preserve the external E058 workflow. The draft campaign starts from fresh factors and seeds.
- Include the Conda installer and reproduction launcher for Windows 11 x64.
