# Historical source lineage

The connector was used to inspect the source, but direct Git cloning was unavailable in the packaging runtime. The following are pinned source references, not copied Git history or assertions of byte-for-byte migration. Newly written/adapted files use descriptive names. No historical experiment outputs were migrated.

- Original main snapshot: `abc0a8cbf9729ff58c26b88cb859e2530c19257a`.
- Six-method archive and algorithm snapshot: `082aa6f7c0db6e09329ff7c4197918b9d9532ef3`.
- `rounding/hyperplane_sweep/arc_search.py`: adapted grouped-event scan from [E038 kernel](https://github.com/heri-espino/maxkcut/blob/082aa6f7c0db6e09329ff7c4197918b9d9532ef3/scripts/experiment038_hs96_kernel.py), blob `59aaf9b3619b4ddede3b5a21a876d95d0d0160af`; independent candidate reconstruction from [prepared sweep](https://github.com/heri-espino/maxkcut/blob/082aa6f7c0db6e09329ff7c4197918b9d9532ef3/scripts/experiment038_prepared_sweep.py), blob `796827f14d8b84e34bd629c1c4c888699cd528ed`.
- `rounding/hyperplane_sweep/centroid_directions.py`: [E036](https://github.com/heri-espino/maxkcut/blob/082aa6f7c0db6e09329ff7c4197918b9d9532ef3/scripts/experiment036_inertia_guided.py), blob `756562638ec69c9bbc3f12cbbf550540c61375ba`.
- `rounding/runner.py`, `benchmarks/runner.py`: redesigned from [E038 six-arm driver](https://github.com/heri-espino/maxkcut/blob/082aa6f7c0db6e09329ff7c4197918b9d9532ef3/scripts/experiment038_hs96.py). New seeds, timing, bounded candidate memory and persistence; not a historical replay.
- `eva/cpu_backend.py`: adapted local-field mathematical update from [sequential Numba EVA](https://github.com/heri-espino/maxkcut/blob/082aa6f7c0db6e09329ff7c4197918b9d9532ef3/src/maxkcut/eva_numba.py), blob `0ea5f757f9fcd4af76febd0b1c3761da1467fc21`; new color ordering and zero-field policy.
- `eva/cuda_backend.py`, `eva/hybrid_backend.py`: new bounded staging prototype inspired by [E050](https://github.com/heri-espino/maxkcut/blob/abc0a8cbf9729ff58c26b88cb859e2530c19257a/scripts/experiment050_eva.py), NOT a port of optimized quantized kernels. [E057 draft](https://github.com/heri-espino/maxkcut/pull/125) remains feasibility evidence, not a production dependency.
- G-set reference table: [pinned legacy source](https://github.com/heri-espino/maxkcut/blob/abc0a8cbf9729ff58c26b88cb859e2530c19257a/papers/applied-soft-computing/supplementary/gset-reference-values.csv), blob `fc85ae7ac58cb36b59d0176c9cc8b158a8d750fd`; retrieve and verify before normalization. References are not universally certified optima.
- SNAP dataset identity: [E043 configuration](https://github.com/heri-espino/maxkcut/blob/abc0a8cbf9729ff58c26b88cb859e2530c19257a/configs/experiment043-snap.json). Adaptive reference unresolved. All 15 graph sources included in manifest, subject to raw hash/preprocessing audit.

## Algorithm attribution to retain

Goemans and Williamson (1995); Rodr├¡guez-Fern├índez et al. (2020), DOI 10.3390/computation8030075, for KMeansNM; Burer, Monteiro and Zhang (2002), rank-two angular rounding, as discussed in the original manuscript. EVA citation and optimized backend provenance must be checked against historical bibliography before publication.

E058 rank-100 factor and rounding sources are pinned in [E058_RANK100.md](E058_RANK100.md). They have not been ported byte-for-byte or run in this repository.
