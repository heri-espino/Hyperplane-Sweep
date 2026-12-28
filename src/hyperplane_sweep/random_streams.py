"""Schedule-independent PCG64 streams for reproducible experiments.

The public ``seed_id`` values are 0..30. A stream is derived from the
master seed, stable dataset/graph identifiers, seed ID, stream ID and (for
method-specific streams) a stable method code. Python's randomized hash is
never used.
"""
import numpy as np

FACTOR = 0
INITIAL = 1
PROPOSAL = 2
FALLBACK = 3
ORDER = 4
METHOD_CODES = {
    "shared": 0,
    "gw": 1,
    "kmeans_nm": 2,
    "hs": 3,
    "chs": 4,
    "phs32": 5,
    "phs96": 6,
}

def seed_entropy(master, dataset, graph, factor_start=0, seed_id=0, stream=0, method="shared"):
    """Return the exact integer entropy tuple used to derive one PCG64 stream."""
    if method not in METHOD_CODES:
        raise ValueError(f"Unknown RNG method namespace: {method}")
    values = (master, dataset, graph, factor_start, seed_id, stream, METHOD_CODES[method])
    if any(isinstance(v, bool) or int(v) != v or int(v) < 0 for v in values):
        raise ValueError("RNG entropy components must be non-negative integers")
    return [int(v) for v in values]

def rng(master, dataset, graph, factor_start=0, seed_id=0, stream=0, method="shared"):
    """Create a deterministic PCG64 generator independent of execution order."""
    sequence = np.random.SeedSequence(seed_entropy(
        master, dataset, graph, factor_start, seed_id, stream, method
    ))
    return np.random.Generator(np.random.PCG64(sequence))
