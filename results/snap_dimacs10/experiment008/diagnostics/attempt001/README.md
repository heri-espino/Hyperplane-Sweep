# experiment008 — failed initialization attempt 001

Workflow run: [52876379112](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52876379112)

The ten-VM dispatch passed the preceding setup and preflight steps. Nine VMs uploaded artifacts with nine preflight receipts and 13 per-graph acquisition receipts. PCAG103A-02 completed steps 1–12 but did not upload its artifact; its graph-level evidence is unavailable.

All 13 graph tasks with uploaded status records failed at shared campaign-manifest registration with a different `campaign_identity_sha256`. The failure occurred before the graph execution loop. No EVA solve, rounding trajectory, or completed graph bundle was produced.

The original campaign manifest included local `metadata.archive_sha256` values for `adaptive` and `liveJournal`. These came from a VM-local download manifest, not from the cohort-wide immutable registry. Since each VM imports only its assigned shard, this field made the campaign identity differ across workers.

The repair is source commit [e360d8b20aaaec28c767d9013f22ac23660f0e26](https://github.com/heri-espino/Hyperplane-Sweep/commit/e360d8b20aaaec28c767d9013f22ac23660f0e26). It removes only `metadata.archive_sha256` from the shared identity snapshot; acquisition hashes remain in per-graph receipts. Its CPU CI run [52943714920](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52943714920) passed all 110 tests.

The original manifest is preserved as `campaign-initialization-attempt001.json`. No graph result directories existed, so the active `campaign.json` was removed atomically with the backup. The corrected first worker will create the new canonical manifest. See `summary.json` for all 13 archive and extracted-matrix checksums, the nine uploaded preflight fingerprints, and each graph failure.
