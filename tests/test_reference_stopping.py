import numpy as np
import pytest

from hyperplane_sweep import Graph, RoundingConfig, run_rounding
from hyperplane_sweep.rounding import runner as rounding_runner


def _config(target):
    return RoundingConfig(
        regime="time", wall_seconds=10.0, max_rounds=20,
        stop_on_reference_target=True, reference_target=float(target),
        reference_target_tolerance=1e-6, reference_target_status="published_optimum",
        reference_target_source="BiqMac Library, Table 6",
        reference_target_source_url="https://biqmac.aau.at/biqmaclib.pdf",
        reference_target_registry_sha256="a" * 64, workers=1,
    )


def test_published_optimum_reached_at_initial_partition_stops_without_iteration():
    graph = Graph.from_edges(2, [0], [1], [1.0])
    factor = np.asarray([[1.0, 0.0], [-1.0, 0.0]])
    initial = np.asarray([1.0, 0.0])
    trace, partition, receipt = run_rounding(
        graph, factor, "gw", initial,
        np.random.default_rng(1), np.random.default_rng(2), _config(1.0),
    )
    assert receipt["stop_reason"] == "published_optimum_reached"
    assert receipt["iterations"] == 0
    assert receipt["best_cut"] == 1.0
    assert receipt["published_optimum_reached"] is True
    assert receipt["certified_optimum_claimed"] is False
    assert len(trace["iteration"]) == 1
    np.testing.assert_array_equal(partition, np.asarray([1, 0], dtype=np.uint8))


def test_published_optimum_reached_after_iteration_stops_that_trajectory(monkeypatch):
    graph = Graph.from_edges(2, [0], [1], [1.0])
    factor = np.asarray([[1.0, 0.0], [1.0, 0.0]])
    initial = np.asarray([0.0, 1.0])

    def exact_candidate(_graph, _factor, _direction):
        return np.asarray([1.0, 0.0]), np.asarray([0, 1], dtype=np.uint8), 1.0

    monkeypatch.setattr(rounding_runner, "propose", exact_candidate)
    trace, partition, receipt = run_rounding(
        graph, factor, "gw", initial,
        np.random.default_rng(3), np.random.default_rng(4), _config(1.0),
    )
    assert receipt["stop_reason"] == "published_optimum_reached"
    assert receipt["iterations"] == 1
    assert receipt["time_to_best_seconds"] >= 0.0
    assert receipt["reference_target_absolute_error"] <= 1e-6
    assert trace["best"][-1] == 1.0
    np.testing.assert_array_equal(partition, np.asarray([0, 1], dtype=np.uint8))


def test_cut_above_published_optimum_is_a_reference_mismatch(monkeypatch):
    graph = Graph.from_edges(2, [0], [1], [1.0])
    factor = np.asarray([[1.0, 0.0], [1.0, 0.0]])
    initial = np.asarray([0.0, 1.0])

    def better_than_reference(_graph, _factor, _direction):
        return np.asarray([1.0, 0.0]), np.asarray([0, 1], dtype=np.uint8), 1.0

    monkeypatch.setattr(rounding_runner, "propose", better_than_reference)
    with pytest.raises(ArithmeticError, match="exceeds the published BiqMac optimum"):
        run_rounding(
            graph, factor, "gw", initial,
            np.random.default_rng(5), np.random.default_rng(6), _config(0.5),
        )
