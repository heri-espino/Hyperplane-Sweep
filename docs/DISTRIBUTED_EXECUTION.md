# Eight-VM distributed execution and GitHub durability

## 1. Design invariants

The eight workers are independent, disposable executors. GitHub is the durable source of truth for completed graph instances; worker-local storage is a cache for EVA factors and active checkpoints.

The system enforces these invariants:

- Production EVA requires a physical NVIDIA CUDA device. No CPU fallback, automatic backend selection, simulator-only execution, hybrid EVA, rank reduction or precision reduction is allowed. The worker fails before input fetching or output creation if the device/driver preflight fails; each graph then receives a rank-specific VRAM preflight.

1. Every worker uses the same frozen campaign identity and graph selection.
2. Graph assignments are deterministic and non-overlapping by default.
3. A graph is executed entirely by one worker: one EVA factor, then all selected seeds and all six methods.
4. No partial graph bundle is published as complete.
5. A graph becomes durable only after its atomic Git commit has been pushed and fetched back with all artifact checksums verified.
6. Completed graph paths are immutable. A different identity is a hard conflict, never an overwrite.
7. Git LFS is forbidden for results. The publisher uses ordinary Git blobs, splits oversized artifacts into checksummed 40 MiB parts and rejects any residual blob above 90 MiB.
8. EVA factors and active checkpoints are worker-local; published receipts retain factor hashes and convergence evidence so a verifier can re-solve EVA.

Before any numerical campaign, complete the read-only eight-VM runner preflight described in [VM_RUNNER_PREFLIGHT.md](VM_RUNNER_PREFLIGHT.md). The preflight must verify eight unique custom runner labels, physical hosts and runner names; matching stable hardware/software fingerprints; the existing Conda environment and explicit package lock; physical CUDA; NTP synchronization; 32-thread capacity; and the exact G-Set/SNAP registry-order shards. It must not install packages, fetch benchmark graphs, solve EVA or publish results.

## 2. Campaign identity

Use one sequential campaign ID for all eight VMs running a given benchmark. Campaign IDs are benchmark-scoped: G-Set pilot `experiment001`, full G-Set `experiment002`, and SNAP its own sequence.

```text
results/gset/experiment001/ # one-graph seed-0 pilot
results/gset/experiment002/ # full 71-graph, 31-seed campaign # one-graph seed-0 pilot
results/gset/experiment002/ # full 71-graph, 31-seed campaign
results/snap_dimacs10/experiment001/
```

Before the campaign, commit the exact source/protocol package to GitHub and record its commit SHA. Check out that same SHA in a clean Git clone on all eight VMs; a remote tag is not required. The pilot source receipt records the commit SHA, tree SHA, protocol checksum, explicit Conda lock hash, pip-freeze hash and hardware-inventory hash. Publishing workers cannot run directly from an extracted ZIP because they need the Git repository and configured remote. The worker requires a clean Git working tree and records `source_commit_sha` in `campaign.json`. Do not pull code updates during the campaign; result publication happens in a temporary detached worktree and does not change the pinned source checkout.

The first worker publishes `campaign.json`. Its identity binds the source/protocol/dataset and exact numerical hardware/software fingerprints. Its identity binds:

- protocol file SHA-256 and protocol ID;
- exact clean source Git commit SHA and source fingerprint;
- benchmark and full selected graph registry snapshot;
- dataset registry SHA-256;
- seed IDs `0..30`, master seed 2026 and PCG64 stream policy;
- six methods, EVA/rounding configuration, stopping policies, CPU worker count and storage mode;
- requested backend policy and worker count;
- stable hardware fingerprint, software environment fingerprint and explicit Conda package-lock SHA-256.

Worker-local acquisition/cache metadata must not enter this identity. In particular,
SNAP `metadata.archive_sha256` is read from each VM's local
`data/cache/snap_dimacs10/download_manifest.json`; a VM imports only its assigned
graphs, so that field is not a cohort-wide input and can differ between workers.
`_stable_record` therefore excludes it (as well as the already-excluded local raw
and canonical graph hashes). Archive and extracted-matrix checksums remain
mandatory in per-graph acquisition receipts and graph provenance. The regression
test constructs two otherwise identical campaign records with different local
archive/cache hashes and requires an identical campaign identity.

`worker-id`, `worker-index`, local path and host-specific hardware measurements are not part of the shared campaign identity. They are recorded per graph. All eight workers must use the same worker count, graph selection, source/protocol, seed list, master seed, hardware fingerprint, software fingerprint and scientific settings. Changing a scientific parameter requires a new sequential campaign ID and protocol review.

## 3. Deterministic sharding

The graph registry order is frozen by its checksum. With eight workers, record position `j` (zero-based) is assigned to worker `j % 8`:

```python
assigned = [record for j, record in enumerate(records) if j % 8 == worker_index]
```

This produces a deterministic partition without a mutable shared queue or lock service. All eight VMs must use the same graph selection and `--worker-count 8`.

`--max-graphs N` limits newly published graphs in one invocation. It does not alter the shard. Re-running the same command first skips graph completion markers already on GitHub, then continues with the next unfinished graph. This supports planned batches such as three graphs per VM invocation.

For failover, use `--reassign-graphs` to run an explicit subset from the same campaign selection. Only do this after the original worker has been confirmed stopped. Duplicate execution is wasteful but safe: the first valid immutable graph commit wins, and the second cannot overwrite it.

## 4. Per-graph state machine

```text
PENDING
  -> LOCAL_RUNNING
  -> LOCAL_VERIFIED
  -> PUBLISH_STAGED
  -> REMOTE_COMMITTED
  -> REMOTE_VERIFIED
  -> COMPLETE
```

The worker only reports `COMPLETE` after `REMOTE_VERIFIED`. A local completed graph whose push failed remains `LOCAL_VERIFIED`; the next invocation retries publication without recomputing completed local trajectories.

The graph bundle is staged in a temporary directory. `artifact_manifest.json` lists every published file's relative path, byte size and SHA-256. `COMPLETED.json` binds the manifest SHA-256, graph identity, campaign identity, graph raw/canonical hashes, factor hash, seed IDs, six methods, verification status and bundle size. Both are included in the same Git commit, so a remote completion marker cannot appear without the rest of the graph bundle.

## 5. What is published and what stays local

Published for every graph:

- graph identity, source URL/reference provenance, raw and canonical graph hashes, `n`, `m` and weight semantics;
- protocol snapshot, campaign identity and source fingerprint;
- EVA backend selection/preflight, rank, dtype, factor hash, objective, convergence thresholds/residuals, per-sweep trace and factor receipt;
- hardware and software inventory, pip and explicit Conda environment locks, resource samples and worker ID;
- all 31 seed records, initial normals and packed initial partitions;
- all six methods' full compressed per-iteration traces, receipts, CPU-seconds, wall seconds, stopping times/reasons, counters and final packed partitions;
- local independent-verification receipt and complete artifact SHA-256 inventory;
- `graph_execution.json` lifecycle/timing aggregate, `worker.json` and `COMPLETED.json` final publication marker. `remote-status` also reports the Git commit SHA and committer timestamp that made the graph durable.

Kept only on the worker:

- EVA factor arrays and memmaps;
- EVA two-slot working checkpoints;
- active rounding checkpoints and resume state;
- temporary JIT/cache files and publication staging directories.

The final partitions are published so any researcher can recompute every Max-Cut score independently from the original graph without trusting the solver's score calculation. The EVA factor is not published. Full pipeline verification re-solves EVA from the published protocol/source and then replays the six methods.

## 6. Shutdown and reset semantics

| Event | Recovery |
|---|---|
| Process interruption, VM remains on | Resume from last valid atomic checkpoint |
| Ordinary VM shutdown/reboot, local disk persists | Reuse local factor/checkpoints and resume the interrupted graph |
| Local disk/VM image completely reset | Fetch GitHub completion markers; skip completed graphs; restart unfinished graph from EVA |
| GitHub unavailable during publication | Keep local verified graph; retry publication later |
| Worker permanently lost | Reassign unfinished graph IDs to another worker after confirming old process stopped |

The system does not claim to resume an unfinished graph after its only local checkpoint has been erased. It guarantees that previously committed complete graphs survive. This is why publication happens immediately after every graph, not at the end of a worker's full shard.

## 7. Concurrent GitHub pushes

Workers publish through a temporary detached Git worktree so they do not modify the source checkout used for computation. For each graph, the publisher:

1. fetches the target branch;
2. checks the immutable result path and campaign/graph identity;
3. adds only the graph result directory;
4. verifies no Git LFS filter applies;
5. creates one graph-scoped commit;
6. pushes without force;
7. if another worker advanced the branch, fetches and rebases the unique graph commit, then retries;
8. fetches the resulting branch and checks every artifact SHA-256 from a clean temporary worktree.

A non-fast-forward race is retried. Authentication, branch-protection, permission and conflicting-identity errors are not treated as successful publication. The worker never force-pushes.

Use a GitHub credential helper or SSH key with least-privilege repository Contents write access. Never pass tokens in remote URLs or store them in the repository. The default branch is `main`; if protected, configure one shared unprotected results branch on every VM.

## 8. Verification commands

```bash
# Remote coverage
hyperplane-sweep remote-status --benchmark gset --campaign-id experiment002 --graphs all

# Verify artifact hashes, input graph, seeds, all partitions and scores
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment002 --graph G1

# Re-solve EVA and compare factor/objective/projection evidence
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment001 --graph G1 --recompute-eva

# Full trajectory replay from a freshly solved EVA factor
hyperplane-sweep verify-published --benchmark gset --campaign-id experiment001 --graph G1 --replay
```

The first verification level is independent of EVA: it checks the downloaded graph, published artifact manifest, initial seed stream, paired initialization, every final partition, every cut score, trace invariants and receipts. The second re-solves EVA and compares objective/feasibility and, where the numerical environment matches, factor hash and initial projections. The third replays all six algorithms to their recorded round counts and compares traces/partition hashes. Bitwise equality across different GPU models or drivers is not guaranteed; campaign identity rejects mismatched GPU/driver and Conda/software fingerprints before a worker joins. Record numerical agreement separately for explicitly designed cross-device studies.

## 9. Reproduction acceptance tests

Before a definitive eight-VM campaign, require evidence for:

- one graph executed on a physical NVIDIA GPU with CPU/GPU objective and feasibility comparison;
- eight simultaneous workers publishing different graph IDs to a test GitHub branch;
- a forced non-fast-forward race with successful rebase/retry;
- interruption during EVA, during rounding, after local verification and during push;
- ordinary reboot resume from local checkpoints;
- simulated total local-storage loss followed by remote skip of completed graphs and recomputation of an unfinished graph;
- immutable duplicate publication and mismatched-campaign rejection;
- clean `verify-published` and full EVA/rounding replay;
- no LFS attributes, oversized-file chunk/reassembly integrity and no result blob exceeding 90 MiB.

These acceptance tests are release gates; local bare-Git tests do not substitute for a real eight-VM GitHub concurrency test.
