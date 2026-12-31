# Reusable EVA factor artifacts

## Purpose

EVA is the expensive graph-level relaxation stage. Rounding experiments should be
able to vary their seeds, methods, iteration budgets and stopping policies without
re-solving an already validated embedding.

The package provides an opt-in, content-addressed local artifact store:

- EVAArtifactStore: immutable factor storage and verification.
- solve_eva_cached: load a matching verified factor or solve EVA once and publish it.
- run_graph(..., eva_store=...) and the CLI --eva-store option: use the store
  from the standard graph runner.

This feature is for future experiments. It does not modify the frozen
experiment007/experiment008 workflows or automatically adopt historical factors.

## Identity and reuse rules

The artifact identity binds:

1. Canonical graph SHA-256.
2. Resolved embedding rank and numerical EVA configuration.
3. Initial RNG state (including the bit-generator state).
4. EVA-only source fingerprint.
5. NumPy, SciPy and Numba versions, plus Numba thread count.

The storage and checkpoint_seconds settings are excluded because they control
I/O, not the mathematical relaxation. Rounding methods, rounding seeds and
rounding stopping policies are also excluded. The EVA-only source fingerprint
intentionally excludes rounding and campaign orchestration modules, so a
rounding-only code change does not invalidate a factor. Update
src/hyperplane_sweep/eva/fingerprint.py whenever the numerical solver gains a
new source dependency.

The full package source fingerprint remains in the original solver state for
campaign provenance. The separate EVA fingerprint is used only for factor
compatibility.

## Publication and verification

A factor is eligible for publication only when EVA reports stop_reason=converged.
Before publication and on every cache hit, the store checks:

- Exact graph, rank, numerical configuration, initial RNG and solver identity.
- Factor shape, dtype, finiteness and SHA-256.
- Independently recomputed relaxation objective.
- Row-unit feasibility and stationarity against the configured tolerances.
- Agreement between the recomputed and recorded objective.

Artifacts are written into a staging directory and published by an atomic
same-filesystem directory rename. Each artifact directory contains factor.npy
and manifest.json. Existing artifacts are immutable. If a directory exists
without a valid manifest, if a checksum fails, or if an identity/audit differs,
the operation raises EVAArtifactIntegrityError; it does not silently overwrite
the artifact or launch another EVA solve.

A cache hit returns a read-only NumPy memory map. The caller can use it directly
for rounding without loading a second full copy into RAM.

## Storage location

Use a persistent local directory outside the repository. On the Windows VMs:

~~~powershell
$evaStore = "$env:LOCALAPPDATA\Hyperplane-Sweep\eva-artifacts"
~~~

The store is deliberately not committed to Git. Large factor matrices can be
many gigabytes, and ordinary Git history is not an artifact database. Keep the
store on a persistent disk with sufficient free space and back it up. The store
is local to one VM; a factor needed on another VM must be transferred together
with its complete content-addressed directory and verified after transfer.
Do not use a multi-writer network share unless an external locking/consistency
policy has been established.

## Usage

### Python API

~~~python
from pathlib import Path
import numpy as np

from hyperplane_sweep.eva import (
    EVAArtifactStore,
    EVAConfig,
    solve_eva_cached,
)

store = EVAArtifactStore(
    Path.home() / ".hyperplane-sweep" / "eva-artifacts"
)
factor, eva_state, artifact = solve_eva_cached(
    graph,
    np.random.default_rng(2026),
    EVAConfig(backend="cuda", rank=100),
    store,
    folder=Path("runs/current-graph/eva"),
)

if eva_state["stop_reason"] != "converged":
    raise RuntimeError("EVA did not converge; no reusable artifact was published")
print(artifact["artifact_id"], artifact["factor_sha256"], artifact["reused"])
~~~

The initial RNG must be constructed identically when looking up an artifact.
A different initial RNG state intentionally produces a different artifact key.

### Graph runner and CLI

~~~python
run_graph(
    graph, run_root, dataset_id, graph_id, starts,
    eva_config, rounding_config,
    benchmark="snap_dimacs10",
    eva_store=Path(r"C:\Users\...\AppData\Local\Hyperplane-Sweep\eva-artifacts"),
)
~~~

Or set the environment variable and run the normal CLI:

~~~powershell
$env:HYPERPLANE_SWEEP_EVA_STORE = "$env:LOCALAPPDATA\Hyperplane-Sweep\eva-artifacts"
python reproduce.py --profile smoke
~~~

The cache is opt-in. Without --eva-store or the environment variable, the
existing solve/checkpoint behavior is unchanged.

## Limitations and migration

- The store currently applies to new solves made through the current
  solve_eva_cached API. It does not automatically import experiment007 or
  experiment008 factors from VM-local run directories. A legacy-factor importer
  must separately verify the original graph, factor checksum, solver receipt,
  rank, precision, convergence and source provenance before adoption.
- The store is a local persistence mechanism, not a cross-VM artifact service.
  Cross-machine distribution and backup remain operational responsibilities.
- The store does not promise bitwise reproducibility across different GPU
  architectures or driver/runtime combinations. The original solve provenance
  is retained in the manifest; reusing a verified factor reuses its exact bytes.
- A nonconverged or sweep-limited factor is never admitted to the reusable store.
- The artifact store does not alter any benchmark protocol or authorize
  cancellation, relabeling or modification of an active experiment.

## Reproduction and tests

Run:

~~~bash
python -m pytest -q
~~~

The new test checks first publication, cache reuse when only I/O settings differ,
exact factor equality, and checksum corruption rejection without an implicit
re-solve.
