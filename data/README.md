# Dataset inputs

G-Set inputs are bundled; other benchmark caches remain external.

- G-Set: `hyperplane-sweep fetch --benchmark gset` fetches the 71 pinned graph files and verifies their pinned Git blob SHA-1 identities. Canonical graph SHA-256 is recorded at run time.
- SNAP/DIMACS10: `hyperplane-sweep fetch --benchmark snap_dimacs10 --graphs all` downloads MatrixMarket archives from the SuiteSparse Matrix Collection, extracts the matrix member without path-based archive extraction, verifies vertex/edge counts, and records raw and canonical SHA-256 values.
- BiqMac: `hyperplane-sweep fetch --benchmark biqmac` downloads the official native Max-Cut archive, audits expected family counts and parsing, verifies each member hash and creates `data/cache/biqmac/manifest.json`.

The SNAP and BiqMac fetchers record observed hashes; the repository does not currently pin independent upstream archive hashes. Treat first downloads as inputs requiring source/version review before a definitive journal run. Reference values are not automatically certified optima. Preserve the downloaded source archives and generated manifests in durable storage for a publication campaign.

## Bundled G-Set inputs

All 71 original raw G-Set files are committed byte-for-byte under \`data/cache/gset/\`, the existing runtime path. See \`data/gset-inputs.json\` for source commit, Git blob SHA-1 and raw SHA-256. Git line-ending conversion is disabled for these inputs. No new download is required for a complete checkout. All other caches remain ignored; do not commit large SNAP archives or historical results as ordinary Git blobs. This is input migration only, not a numerical run.
