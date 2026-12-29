"""Continuation uses the existing receipt/trajectory and exactly the same RNG stream."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from hyperplane_sweep import Graph, RoundingConfig, run_rounding
from hyperplane_sweep.execution import continuation
from hyperplane_sweep.rounding import METHODS


def instance():
    graph = Graph.from_edges(6, np.array([0, 0, 1, 1, 2, 2]),
                             np.array([3, 4, 4, 5, 3, 5]), np.ones(6))
    factor = np.random.default_rng(44).normal(size=(6, 4))
    factor /= np.linalg.norm(factor, axis=1)[:, None]
    return graph, factor, np.random.default_rng(45).normal(size=4)


def streams():
    return np.random.default_rng(101), np.random.default_rng(202)


def result(graph, factor, normal, method, config):
    trace, x, receipt = run_rounding(graph, factor, method, normal, *streams(), config)
    return {**trace, "best_partition": np.packbits(x)}, receipt


@pytest.mark.parametrize("method", METHODS)
def test_terminal_continuation_equals_uninterrupted(method, monkeypatch):
    graph, factor, normal = instance()
    old = RoundingConfig(max_rounds=3, iteration_patience=10, workers=2,
                         gw_patience_enabled=False)
    new = replace(old, max_rounds=8)
    arrays, receipt = result(graph, factor, normal, method, old)
    full, full_receipt = result(graph, factor, normal, method, new)
    calls = []
    original = continuation.run_rounding

    def tracked(*args, **kwargs):
        calls.append(kwargs.get("resume_state"))
        return original(*args, **kwargs)

    monkeypatch.setattr(continuation, "run_rounding", tracked)
    extended, rec, delta, rebuilt = continuation.extend_trajectory(
        graph, factor, normal, receipt, arrays, *streams(), new)
    assert not rebuilt
    assert delta == full_receipt["rounds"] - receipt["rounds"]
    assert len(calls) == int(delta > 0)
    assert all(state is not None for state in calls)
    for key in continuation.SCIENTIFIC_TRACE_KEYS + ("best_partition",):
        np.testing.assert_array_equal(extended[key], full[key])
    continuation._same_prefix(arrays, extended, continuation.TRACE_KEYS)
    assert rec["best_cut"] == full_receipt["best_cut"]


def test_gw_runs_to_ceiling_without_patience():
    graph, factor, normal = instance()
    # A patience of one would stop this small graph almost immediately.
    c = RoundingConfig(max_rounds=25, iteration_patience=1, workers=2,
                       gw_patience_enabled=False)
    arrays, rec = result(graph, factor, normal, "gw", c)
    assert rec["rounds"] == 25
    assert rec["stop_reason"] == "iteration_limit"
    assert rec["iteration_patience"] is None
    _, other = result(graph, factor, normal, "gw", replace(c, gw_patience_enabled=True))
    assert other["rounds"] < 25
    assert other["stop_reason"] == "iteration_patience"


@pytest.mark.parametrize("method", ("gw", "hs", "chs", "phs32", "phs96"))
def test_legacy_prefix_reconstruction_preserves_old_times(method):
    graph, factor, normal = instance()
    old = RoundingConfig(max_rounds=10, iteration_patience=1, workers=2)
    arrays, receipt = result(graph, factor, normal, method, old)
    receipt.pop("terminal_state")
    receipt["stopping_policy"].pop("gw_patience_enabled")
    new = replace(old, max_rounds=15, iteration_patience=15, gw_patience_enabled=False)
    with pytest.raises(ValueError, match="Legacy"):
        continuation.extend_trajectory(graph, factor, normal, receipt, arrays, *streams(), new)
    extended, rec, _, rebuilt = continuation.extend_trajectory(
        graph, factor, normal, receipt, arrays, *streams(), new, reconstruct_legacy=True)
    assert rebuilt
    full, expected = result(graph, factor, normal, method, new)
    for key in continuation.SCIENTIFIC_TRACE_KEYS + ("best_partition",):
        np.testing.assert_array_equal(extended[key], full[key])
    continuation._same_prefix(arrays, extended, continuation.TRACE_KEYS)
    assert rec["best_cut"] == expected["best_cut"]


def test_decreasing_budget_is_rejected():
    graph, factor, normal = instance()
    c = RoundingConfig(max_rounds=5, iteration_patience=5, workers=2,
                       gw_patience_enabled=False)
    arrays, receipt = result(graph, factor, normal, "gw", c)
    with pytest.raises(ValueError, match="must not decrease"):
        continuation.extend_trajectory(graph, factor, normal, receipt, arrays,
                                       *streams(), replace(c, max_rounds=4))
