# G-Set — ten-machine integration experiment

Shared experiment ID: experiment004. One graph per physical VM; one common EVA factor per graph; seed 0; all six methods; master seed 2026; protocol v7; prescribed G-Set rank; 32 threads; physical CUDA only. Original SHA-verified input files are tracked in Git. No graph downloads or dependency installation during numerical jobs.

| VM | Graph | Result directory |
|---|---|---|
| PCAG103A-02 | G1 | G1/ |
| PCAG103A-03 | G2 | G2/ |
| PCAG103A-08 | G3 | G3/ |
| PCAG103A-15 | G4 | G4/ |
| PCAG103A-18 | G5 | G5/ |
| PCAG103A-19 | G6 | G6/ |
| PCAG103A-20 | G7 | G7/ |
| PCAG103A-21 | G8 | G8/ |
| PCAG103A-22 | G9 | G9/ |
| PCAG103A-23 | G10 | G10/ |

All ten graphs belong to **one experiment**, with descriptive graph directories `experiments/gset/G1/` through `G10/`. Each result bundle is atomically published to main after independent local verification. Per-graph immutable source/environment receipts are in `_provenance/Gi.json`; they distinguish the exact host-specific runtime identities. Hosts have differing resolved package versions, so this is an integration test, not a claim of homogeneous-environment numerical equivalence. The original strict production worker identity and release gates remain unchanged. Production experiment002 (31 seeds) remains reserved. The original eight logical partitions are unchanged; each one-graph integration task uses index zero. VM 13 is excluded.

Workflow: GSet ten-VM integration experiment on the active experimental branch. It pins the same source SHA across jobs, verifies Git, Conda, physical CUDA, CPU capacity, clock sync and input integrity, publishes independently verified bundles, then fetches and replays the results. It retains local evidence even on failure. Do not overwrite completed graph paths. First integration run [52478228417](https://github.com/heri-espino/Hyperplane-Sweep/actions/runs/52478228417): nine of ten graph jobs passed including remote replay, and nine graph bundles were committed to main. G4 on VM15 stopped before EVA because two untracked infrastructure directories made its checkout dirty. The scoped recovery workflow preserves these directories outside the checkout and requests a retry of only the failed original job, with unchanged source cba1986. G4 subsequently passed on the original source revision; all ten graph jobs now pass remote publication and independent replay. Check COMPLETED.json and remote replay outcomes. Do not pool this single-seed test into definitive results.

## Follow-up 31-seed trial

The owner authorized G-Set protocol v8 (patience 100, maximum 1,000 iterations). See [iterations1000-patience100-seeds31](iterations1000-patience100-seeds31/README.md). The seed-0 graph directories above remain immutable.
