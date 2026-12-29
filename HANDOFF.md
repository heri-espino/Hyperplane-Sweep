# Handoff — development migration

Status: candidate CPU solver and rounding pipeline implemented; historical arc algorithm adapted, not byte-identical. GPU/hybrid implementations are bounded staging prototypes rather than optimized E050 port. No GPU execution in the packaging environment. No real benchmark results generated. Historical remote is unchanged. The previous protocol draft is carried over; it is not wired as a publication configuration yet.

Next: (1) inspect source map and port optimized E050/E057 kernels as appropriate, (2) validate GPU/CPU/memmap numerical and performance agreement, (3) prepare frozen dataset/precision/hardware manifests, (4) implement production scheduler, persistent upload, partial rounding resume, resource pilot, convergence analysis and manuscript generation, (5) freeze version and execute only after sign-off. See docs/RELEASE_GATES.md. See the [nine planned experiments](README.md#experiments). Do not invent results.

Rank correction: use fixed rank 100 on SNAP/DIMACS10, prescribed rank on G-set. Preserve E058 as a distinct external development workflow; use its tested source as a migration reference, not as proof of equivalence of the new solver. The new protocol uses 48 paired starts on both benchmarks, with master seed 2026 and graph/start-specific streams. E058 remains a separate one-start pilot; its earlier planned 30-start extension is superseded for the new repository, not modified on the active branch.

Audit the official Biq Mac archive and references, validate the plotting palette and data, and freeze the proposed 48-start Biq Mac plan before launch. The inference and plotting modules draw on E059. See [Biq Mac and inference provenance](provenance/E059_E061.md).

## VM provisioning on main

Owner authorized centralized Windows environment installation independent of experiment branches. See docs/VM_PROVISIONING.md and .github/workflows/provision-windows.yml. Eight labels: 02, 03, 08, 13, 15, 21, 22, 23. The standalone physical CUDA test is required; VM 13's feature-branch G1 pilot failed with the _rt DLL error (run 52467363201). No numerical results were produced by that pilot. Do not infer readiness until the actual kernel test and campaign-specific release gates pass.

## Active VM pool

Owner retired PCAG103A-13. The seven confirmed alternatives (02, 03, 08, 15, 21, 22, 23) passed provisioning and physical CUDA kernel validation in run 52468161551. The installer on main accepts explicit additional two-digit runner labels; the three additional runners are 18, 19 and 20. All ten are now the default provisioning pool, excluding 13. Do not schedule label 13. Do not treat the successful smoke test as authorization for the definitive scientific campaign.

VM 02 pilot 52471699886 passed physical CUDA, but stopped before EVA at the missing Git executable. Conda-managed Git is now installed and checked by the provisioning workflow. No scientific result was produced in that run.

## Migration baseline correction

Read docs/MIGRATION_BASELINE.md before any further numerical changes. Owner requests preservation of the previously working implementation and raw graph inputs. The input-only import does not authorize a new numerical run or merge. All ten eligible hosts passed provisioning; experiment003 completed EVA and six trajectories but failed timing verification. Preserve the receipt; do not overwrite immutable campaign manifests.

## SNAP local archives — owner-approved recovery

The owner supplied all 15 original Matrix Market archives in the same OneDrive SNAP folder on each approved VM, under the runner user's profile (OneDrive - Fundacion Universidad de las Americas Puebla/SNAP). Use .github/workflows/snap-local-archives.yml on main, with the exact original numerical source 76d1bc5cfe22516ae908bb05231e662597e486ab. No SuiteSparse HTTP acquisition is needed. The wrapper matches the registry matrix names, accepts .tar/.tar.gz/.tgz, detects gzip by magic bytes, copies the original archive to persistent VM input storage without modifying OneDrive, safely extracts only the expected .mtx member, hashes archive and extracted bytes, and refuses conflicting cached or frozen inputs. The pinned fetch_snap.py then validates dimensions/canonical hashes using the pre-existing matrix, records the archive hash in the registry-derived graph provenance, and runs the unchanged experiment007 task. No numerical code, seed, rank, or source identity changes. All ten original SNAP assignments are retained. Run SNAP only, initial 1,000-iteration cap, patience 100, GW cap-only, 31 seeds, rank 100, physical CUDA, 32 workers, exact reference runtime, independent publication and replay. G-Set 10,000-iteration extensions are untouched. Separate future SNAP budget extension is not dispatched by this workflow. OneDrive files may be online-only placeholders: actual byte access and successful extraction are required before numerical execution. Acquisition and verification receipts are retained in workflow artifacts and graph hashes in the published graph provenance. Keep the original OneDrive archives; do not commit huge raw inputs. The archive availability and SNAP numerical completion are not yet verified. No BiqMac or VM13.
