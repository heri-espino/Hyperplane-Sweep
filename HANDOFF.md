# Handoff — development migration

Status: candidate CPU solver and rounding pipeline implemented; historical arc algorithm adapted, not byte-identical. GPU/hybrid implementations are bounded staging prototypes rather than optimized E050 port. No GPU execution in the packaging environment. No real benchmark results generated. Historical remote is unchanged. The previous protocol draft is carried over; it is not wired as a publication configuration yet.

Next: (1) inspect source map and port optimized E050/E057 kernels as appropriate, (2) validate GPU/CPU/memmap numerical and performance agreement, (3) prepare frozen dataset/precision/hardware manifests, (4) implement production scheduler, persistent upload, partial rounding resume, resource pilot, convergence analysis and manuscript generation, (5) freeze version and execute only after sign-off. See docs/RELEASE_GATES.md. See the [nine planned experiments](README.md#experiments). Do not invent results.

Rank correction: use fixed rank 100 on SNAP/DIMACS10, prescribed rank on G-set. Preserve E058 as a distinct external development workflow; use its tested source as a migration reference, not as proof of equivalence of the new solver. The new protocol uses 48 paired starts on both benchmarks, with master seed 2026 and graph/start-specific streams. E058 remains a separate one-start pilot; its earlier planned 30-start extension is superseded for the new repository, not modified on the active branch.

Revision 3: inspect provenance/E059_E061.md; audit official Biq Mac archive and references, validate plotting palette and actual data, freeze 48-start Biq Mac proposal before launch. E059 inference and plotting modules are adapted, not historical byte copies.
