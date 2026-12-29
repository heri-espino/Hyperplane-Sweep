# Input graphs

See `configs/datasets/` for stable graph IDs and source identities. Download to `data/cache/` (ignored). Preserve upstream licenses and verify the raw bytes and canonical graph hash. SNAP preprocessing and hashes must be verified before freeze. No historical factors are required.

## Bundled G-Set inputs

All 71 original raw G-Set files are committed byte-for-byte under \`data/cache/gset/\`, the existing runtime path. See \`data/gset-inputs.json\` for source commit, Git blob SHA-1 and raw SHA-256. Git line-ending conversion is disabled for these inputs. No new download is required for a complete checkout. All other caches remain ignored; do not commit large SNAP archives or historical results as ordinary Git blobs. This is input migration only, not a numerical run.
