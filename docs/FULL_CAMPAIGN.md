# Full G-Set and SNAP/DIMACS10 experiment

Experiment007, protocol v10. Owner authorized execution of all 71 original G-Set graphs and all 15 SNAP/DIMACS10 graphs on the ten validated physical Windows VMs, using paired seed IDs 0–30. BiqMac and VM13 remain excluded. There are 15,996 rounding trajectories (not counting independent verification).

## Scientific settings

Same stopping policy on both benchmark families: 1,000 native iterations maximum; patience 100 consecutive non-improving iterations for HS, CHS, PHS32, PHS96 and KMeansNM; KMeansNM additionally stops at a fixed point. GW has no patience stop. This extends the latest G-Set policy to SNAP/DIMACS10, which previously had patience 10 / cap 500,000. Master seed 2026, one physical CUDA EVA factor per graph, G-Set prescribed rank, SNAP fixed rank 100, existing EVA convergence tolerances unchanged, 32 CPU workers, BLAS threads 1. No wall-clock scientific stop or CPU fallback.

## Allocation and admission

Exact frozen assignments are in configs/hardware/full-campaign-assignments.json. G-Set registry order round-robin over all ten labels, keeping the original G1–G10 owners. SNAP graphs are assigned greedily by edge count. One graph is the scheduling/atomic publication unit; each host executes its own graph list serially (G-Set first, SNAP next). The logical per-graph worker index remains zero/count eight for backwards-compatible internal identity; physical host count is ten. Every admitted host must independently match the exact shared stable hardware/environment reference from the seven matching v8 G-Set bundles, with only the current protocol-file hash substituted. A mismatched or unavailable host cannot execute its tasks. No package re-solving, no admin access. This per-host common-reference gate replaces the older eight-host aggregate workflow for this campaign without relaxing equality requirements. Verify source SHA, clean checkout, physical CUDA kernel, NTP, CPU affinity and package locks before numerical execution.

## Preservation and continuation

Same canonical graph directories as the 31-seed G-Set trial: experiments/gset/iterations1000-patience100-seeds31/Gi/. Existing v8 completed graphs are migrated in place on the original host: exact original factor reused if available, otherwise exact SHA-256-matched re-solve; one-time deterministic prefix reconstruction because v8 deleted terminal state; only GW needs additional rounds at unchanged budget. Keep original recorded trajectory timings. No duplicate experiment folders. The two failed v8 graphs retain their local checkpoints; incomplete prior provenance receipts may be superseded only when their graph path is absent and the exact old receipt still matches, with Git history retaining the old revision. No interruption of old running jobs; the same runner serializes its tasks. Fresh v10 results preserve the G-Set factor and compact terminal state in existing receipts. SNAP results preserve terminal state, but large factors and downloaded archives remain in persistent VM storage, not ordinary Git blobs. Their checksums and canonical graph identity are recorded; a durable off-VM backup for these large arrays/archives is still needed. SNAP raw hashes are frozen on the first validated download; no claim of preexisting pinned archive equivalence.

## Reproduction

Workflow .github/workflows/gset-snap-full-campaign.yml, pinned source SHA, CPU regression gate, one job per label. Source uses the existing user-owned Conda environment. Per-host runtime reference and assignments are versioned. Each graph is independently locally verified before normal atomic publication to main, followed by remote EVA recomputation and replay of all 186 trajectories. The VM job continues to its next assigned graph after a graph-specific error; failed graphs/checkpoints are preserved. All graph status and remote replay receipts are uploaded in the run artifacts. A retry at the same source can skip published graph computation; it may repeat remote replay. No cross-benchmark inferential claim until all 86 graphs pass under v10.

Output paths:
- experiments/gset/iterations1000-patience100-seeds31/Gi/
- experiments/snap_dimacs10/iterations1000-patience100-seeds31/<graph>/

Results and coverage: pending full-campaign execution. Latest pre-change v9 CPU regression 106 passed (52483749171). Full v10 regression and physical preflight are required.

## Targeted SNAP acquisition retry

Original experiment007 run 52536987231 encountered HTTP 403 on the initial SNAP download attempts. G-Set results are not rerun. Owner authorized a retry. New main-only workflow .github/workflows/retry-snap-amazon.yml uses VM19, pinned source 76d1bc5cfe22516ae908bb05231e662597e486ab and the exact reference runtime. It attempts only Amazon via the official Matrix Market link currently exposed on the SuiteSparse Amazon page (https://suitesparse-collection-website.herokuapp.com/MM/SNAP/com-Amazon.tar.gz), checks the expected archive member and records the effective URL and SHA-256, then uses the unchanged experiment007 graph task, original seeds and policy. It preserves an existing cache, does not retry a 403, and does not trigger the other SNAP downloads automatically. Existing workers on VM02/23 remain untouched. Acquisition and verification receipts are uploaded. No change to numerical source, and no new cohort ID.
