"""Regression for descriptive paths and accumulated device timing."""
import numpy as np
import pytest
from hyperplane_sweep import Graph
from hyperplane_sweep.eva import solver, cuda_backend
from hyperplane_sweep.execution.publishing import gset_integration_paths


def test_integration_paths():
    assert gset_integration_paths("gset", "experiment004", "G1") == (
        "experiments/gset/_provenance/G1.json", "experiments/gset/G1")
    assert gset_integration_paths("gset", "experiment005", "G1") == (
        "experiments/gset/iterations1000-patience100-seeds31/_provenance/G1.json",
        "experiments/gset/iterations1000-patience100-seeds31/G1")
    assert gset_integration_paths("gset", "experiment006", "G1") == gset_integration_paths("gset", "experiment005", "G1")
    assert gset_integration_paths("gset", "experiment007", "G81")[1].endswith("/G81")
    assert gset_integration_paths("snap_dimacs10", "experiment007", "amazon")[1] == "experiments/snap_dimacs10/iterations1000-patience100-seeds31/amazon"
    for args in [("gset", "experiment007", "G68"), ("snap_dimacs10", "experiment004", "G1"),
                 ("gset", "experiment002", "G1"),
                 ("gset", "experiment004", "../G1")]:
        with pytest.raises(ValueError):
            gset_integration_paths(*args)


def test_gpu_device_time_accumulates_each_sweep(monkeypatch):
    class FakeBackend:
        def __init__(self, workspace):
            self.i = 0

        def begin_sweep(self, adjacency, y, colors):
            pass

        def update(self, adjacency, y, rows):
            return 1.0

        def end_sweep(self, y):
            self.i += 1
            return self.i * 100

    monkeypatch.setattr(cuda_backend, "CUDABackend", FakeBackend)
    graph = Graph.from_edges(4, np.array([0, 1]), np.array([2, 3]), np.ones(2))
    config = solver.EVAConfig(backend="cuda", rank=2, min_sweeps=3, max_sweeps=3,
                              objective_window=2, audit_interval_sweeps=3)
    _, state = solver.solve_eva(graph, np.random.default_rng(2026), config)
    assert state["trace"]["gpu_device_ns"] == [100, 200, 300]
    assert state["trace"]["cumulative_gpu_device_ns"] == [100, 300, 600]
    assert state["algorithm_gpu_device_ns"] == 600
