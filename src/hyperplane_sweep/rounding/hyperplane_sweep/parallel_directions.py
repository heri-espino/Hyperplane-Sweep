"""Bounded-memory parallel candidates sharing a single incumbent.

PHS32/PHS96 use a persistent ThreadPoolExecutor whose workers execute the
Numba ``nogil`` arc kernel concurrently. Candidate order is deterministic:
results are consumed in proposal order and the earliest strict winner wins ties.
"""
from concurrent.futures import ThreadPoolExecutor
from ..geometry import project, tangent
from .arc_search import sweep


def _evaluate_batch(graph, y, r, x, best, proposals, workers, executor):
    aa = project(y, r)

    def evaluate(z):
        return sweep(graph, y, r, tangent(r, z), x, best, aa)

    winner = (r, x, best)
    intervals = 0
    invalid = 0
    scores = []
    # Submit bounded waves: PHS96 with 32 workers runs three waves of 32.
    for offset in range(0, len(proposals), workers):
        wave = proposals[offset:offset + workers]
        for rr, xx, value, count, ok in executor.map(evaluate, wave):
            intervals += count
            invalid += int(not ok)
            scores.append(value)
            if value > winner[2] + 1e-8:
                winner = (rr, xx, value)
    return (*winner, intervals, invalid, scores)


def batch(graph, y, r, x, best, proposals, workers=1, executor=None):
    """Evaluate a candidate batch using an optional persistent worker pool."""
    workers = max(1, min(int(workers), len(proposals)))
    if executor is not None:
        return _evaluate_batch(graph, y, r, x, best, proposals, workers, executor)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="phs-candidate") as pool:
        return _evaluate_batch(graph, y, r, x, best, proposals, workers, pool)
