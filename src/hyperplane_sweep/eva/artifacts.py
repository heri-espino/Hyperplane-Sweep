"""Immutable, content-addressed storage for converged EVA factors.

The store is opt-in and belongs on persistent storage outside the Git checkout.
A cache hit is accepted only after identity, checksum, objective, feasibility and
stationarity checks. Corruption is an error, never a reason to silently re-solve.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
import copy
import hashlib
import json
import os
import shutil
import tempfile

import numba
import numpy as np
import scipy

from ..benchmarks.persistence import atomic_json, sha256
from ..objective import factor_objective
from .convergence import audit_factor
from .fingerprint import eva_solver_fingerprint
from .memory_planner import prescribed_rank
from .solver import EVAConfig, solve_eva


class EVAArtifactIntegrityError(RuntimeError):
    """An EVA artifact exists but does not pass its integrity checks."""


def _normalised_config(config: dict, rank: int) -> dict:
    value = dict(config)
    value["rank"] = int(rank)
    # These options affect I/O only, not the mathematical factor.
    value.pop("storage", None)
    value.pop("checkpoint_seconds", None)
    return value


def _canonical_json(value: dict) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _arrays_equal(left, right) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    for start in range(0, left.shape[0], 4096):
        if not np.array_equal(left[start:start + 4096], right[start:start + 4096]):
            return False
    return True


class EVAArtifactStore:
    """Persistent local store for immutable, verified EVA factor matrices."""

    schema_version = 1

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()

    def identity(self, graph, rng, config: EVAConfig) -> dict:
        if not isinstance(config, EVAConfig):
            raise TypeError("config must be an EVAConfig")
        rank = prescribed_rank(graph.n) if config.rank is None else config.rank
        if isinstance(rank, bool) or not isinstance(rank, Integral) or not 1 <= rank <= graph.n:
            raise ValueError("EVA rank must be an integer in [1, n]")
        rank = int(rank)
        if not hasattr(rng, "bit_generator"):
            raise TypeError("rng must be a NumPy Generator")
        return {
            "schema_version": self.schema_version,
            "graph_sha256": graph.digest(),
            "rank": rank,
            "config": _normalised_config(asdict(config), rank),
            "initial_rng": copy.deepcopy(rng.bit_generator.state),
            "eva_solver_sha256": eva_solver_fingerprint(),
            "software": {
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "numba": numba.__version__,
                "numba_threads": numba.get_num_threads(),
            },
        }

    @staticmethod
    def _artifact_id(identity: dict) -> str:
        return hashlib.sha256(_canonical_json(identity)).hexdigest()

    @staticmethod
    def _validate_state_identity(graph, identity: dict, state: dict) -> None:
        saved = state.get("identity")
        if not isinstance(saved, dict):
            raise EVAArtifactIntegrityError("EVA state has no solver identity")
        rank = identity["rank"]
        checks = {
            "graph_sha256": graph.digest(),
            "rank": rank,
            "eva_source_sha256": identity["eva_solver_sha256"],
            "initial_rng": identity["initial_rng"],
            "numpy": identity["software"]["numpy"],
            "scipy": identity["software"]["scipy"],
            "numba": identity["software"]["numba"],
            "threads": identity["software"]["numba_threads"],
        }
        for key, expected in checks.items():
            if saved.get(key) != expected:
                raise EVAArtifactIntegrityError(
                    f"EVA state identity mismatch for {key}"
                )
        saved_config = saved.get("config")
        if not isinstance(saved_config, dict) or (
            _normalised_config(saved_config, rank) != identity["config"]
        ):
            raise EVAArtifactIntegrityError("EVA numerical configuration mismatch")
        if state.get("stop_reason") != "converged":
            raise EVAArtifactIntegrityError(
                "Only converged EVA factors can be reused"
            )

    @staticmethod
    def _validate_factor(graph, factor, config: EVAConfig, state: dict) -> dict:
        rank = state.get("identity", {}).get("rank")
        if (
            getattr(factor, "ndim", 0) != 2
            or rank is None
            or factor.shape != (graph.n, int(rank))
        ):
            raise EVAArtifactIntegrityError("EVA factor has an invalid shape")
        if np.dtype(factor.dtype) != np.dtype(config.dtype):
            raise EVAArtifactIntegrityError("EVA factor dtype does not match config")
        for start in range(0, graph.n, 4096):
            if not np.isfinite(factor[start:start + 4096]).all():
                raise EVAArtifactIntegrityError("EVA factor contains nonfinite values")

        objective = float(factor_objective(graph, factor))
        unit_error, stationarity = map(
            float,
            audit_factor(
                graph.adjacency.indptr,
                graph.adjacency.indices,
                graph.adjacency.data,
                factor,
            ),
        )
        if not np.isfinite(objective) or not np.isfinite(unit_error) or not np.isfinite(stationarity):
            raise EVAArtifactIntegrityError("EVA factor audit returned nonfinite values")
        if unit_error > config.unit_tolerance + 1e-12:
            raise EVAArtifactIntegrityError("EVA factor failed the unit-norm audit")
        if stationarity > config.stationarity_tolerance + 1e-12:
            raise EVAArtifactIntegrityError("EVA factor failed the stationarity audit")

        recorded = state.get("objective")
        if recorded is None or not np.isfinite(float(recorded)):
            raise EVAArtifactIntegrityError("EVA state has no finite objective")
        tolerance = max(1e-8, 1e-10 * max(1.0, abs(objective), abs(float(recorded))))
        if abs(objective - float(recorded)) > tolerance:
            raise EVAArtifactIntegrityError("Stored EVA objective does not match factor")
        return {
            "objective": objective,
            "unit_error": unit_error,
            "stationarity_angle": stationarity,
        }

    def _directory(self, identity: dict) -> tuple[str, Path]:
        artifact_id = self._artifact_id(identity)
        return artifact_id, self.root / artifact_id

    def _receipt(self, manifest: dict, directory: Path, *, reused: bool) -> dict:
        return {
            "artifact_id": manifest["artifact_id"],
            "factor_sha256": manifest["factor_sha256"],
            "artifact_path": str(directory.resolve()),
            "factor_path": str((directory / "factor.npy").resolve()),
            "manifest_path": str((directory / "manifest.json").resolve()),
            "reused": bool(reused),
            "verification": manifest["verification"],
        }

    def load(self, graph, config: EVAConfig, identity: dict):
        artifact_id, directory = self._directory(identity)
        manifest_path = directory / "manifest.json"
        if not directory.exists():
            raise FileNotFoundError(f"EVA artifact not found: {artifact_id}")
        if not manifest_path.is_file():
            raise EVAArtifactIntegrityError(
                f"Incomplete EVA artifact directory: {directory}"
            )
        try:
            with manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
        except (OSError, json.JSONDecodeError) as error:
            raise EVAArtifactIntegrityError("Cannot read EVA artifact manifest") from error

        if manifest.get("schema_version") != self.schema_version:
            raise EVAArtifactIntegrityError("Unsupported EVA artifact schema")
        if manifest.get("artifact_id") != artifact_id or manifest.get("identity") != identity:
            raise EVAArtifactIntegrityError("EVA artifact identity mismatch")
        if manifest.get("factor_file") != "factor.npy":
            raise EVAArtifactIntegrityError("Unexpected EVA factor filename")

        factor_path = directory / "factor.npy"
        if not factor_path.is_file():
            raise EVAArtifactIntegrityError("EVA factor file is missing")
        if sha256(factor_path) != manifest.get("factor_sha256"):
            raise EVAArtifactIntegrityError("EVA factor checksum mismatch")
        try:
            factor = np.load(factor_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            raise EVAArtifactIntegrityError("Cannot load EVA factor matrix") from error

        state = manifest.get("state")
        if not isinstance(state, dict):
            raise EVAArtifactIntegrityError("EVA artifact has no solver state")
        self._validate_state_identity(graph, identity, state)
        verification = self._validate_factor(graph, factor, config, state)
        for key, value in verification.items():
            stored = manifest.get("verification", {}).get(key)
            if stored is None or not np.isclose(
                float(stored), value, rtol=1e-10, atol=1e-12
            ):
                raise EVAArtifactIntegrityError(
                    f"EVA artifact verification receipt mismatch for {key}"
                )
        return factor, manifest

    def publish(
        self,
        graph,
        factor,
        state: dict,
        config: EVAConfig,
        identity: dict,
        *,
        provenance: dict | None = None,
    ) -> dict:
        if state.get("stop_reason") != "converged":
            raise ValueError("Refusing to publish a nonconverged EVA factor")
        self._validate_state_identity(graph, identity, state)
        verification = self._validate_factor(graph, factor, config, state)
        artifact_id, directory = self._directory(identity)

        if directory.exists():
            existing, manifest = self.load(graph, config, identity)
            if not _arrays_equal(existing, factor):
                raise EVAArtifactIntegrityError(
                    "Immutable EVA artifact already exists with different factor values"
                )
            return self._receipt(manifest, directory, reused=True)

        self.root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(
            prefix=f".{artifact_id}.staging-", dir=self.root
        ))
        try:
            factor_path = staging / "factor.npy"
            with factor_path.open("wb") as stream:
                np.save(stream, factor, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())

            manifest = {
                "schema_version": self.schema_version,
                "artifact_id": artifact_id,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "identity": identity,
                "factor_file": "factor.npy",
                "factor_sha256": sha256(factor_path),
                "shape": list(factor.shape),
                "dtype": str(factor.dtype),
                "verification": verification,
                "state": state,
                "provenance": provenance or {},
            }
            atomic_json(staging / "manifest.json", manifest)
            try:
                os.rename(staging, directory)
            except OSError:
                if not directory.exists():
                    raise
                existing, existing_manifest = self.load(graph, config, identity)
                if not _arrays_equal(existing, factor):
                    raise EVAArtifactIntegrityError(
                        "Concurrent EVA publication produced different factor values"
                    )
                return self._receipt(existing_manifest, directory, reused=True)
            return self._receipt(manifest, directory, reused=False)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)


def solve_eva_cached(
    graph,
    rng,
    config: EVAConfig,
    store: EVAArtifactStore | str | Path,
    folder: str | Path | None = None,
    resume: bool = False,
    *,
    provenance: dict | None = None,
):
    """Load a verified factor or solve EVA once and publish it to the store.

    Returns (factor, solver_state, artifact_receipt). The receipt is None when
    EVA does not converge; such a factor is never admitted to the store.
    """
    if not isinstance(store, EVAArtifactStore):
        store = EVAArtifactStore(store)
    identity = store.identity(graph, rng, config)
    try:
        factor, manifest = store.load(graph, config, identity)
        _, directory = store._directory(identity)
        return factor, manifest["state"], store._receipt(
            manifest, directory, reused=True
        )
    except FileNotFoundError:
        pass

    factor, state = solve_eva(
        graph, rng, config, folder=folder, resume=resume
    )
    if state.get("stop_reason") != "converged":
        return factor, state, None
    receipt = store.publish(
        graph, factor, state, config, identity, provenance=provenance
    )
    return factor, state, receipt
