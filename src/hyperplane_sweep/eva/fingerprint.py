"""Fingerprint only source that can change the numerical EVA factor.

Update EVA_SOURCE_FILES whenever a new source module becomes a numerical dependency
of the relaxation solver. Rounding and campaign orchestration are deliberately
excluded so that changing a rounding method does not invalidate reusable factors.
"""
from pathlib import Path
import hashlib

EVA_SOURCE_FILES = (
    "graph.py",
    "objective.py",
    "eva/coloring.py",
    "eva/cpu_backend.py",
    "eva/cuda_backend.py",
    "eva/hybrid_backend.py",
    "eva/memory_planner.py",
    "eva/convergence.py",
    "eva/checkpoint.py",
    "eva/solver.py",
    "eva/fingerprint.py",
)


def eva_solver_fingerprint() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in EVA_SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"Missing EVA source dependency: {relative}")
        digest.update(relative.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()
