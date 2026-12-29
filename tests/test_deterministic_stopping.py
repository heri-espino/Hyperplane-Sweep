from types import SimpleNamespace

import numpy as np

from hyperplane_sweep import Graph, RoundingConfig, run_rounding
from hyperplane_sweep.execution.campaign import _build_configs, _protocol_document


def test_gset_and_snap_protocols_use_iteration_only_stopping():
    protocol, _ = _protocol_document()
    for benchmark in ("gset", "snap_dimacs10"):
        spec = protocol["rounding"][benchmark]
        assert spec["regime"] == "patience"
        assert spec["iteration_patience"] == (100 if benchmark == "gset" else 10)
        assert spec["max_iterations"] == (1000 if benchmark == "gset" else 500000)
        assert "max_wall_seconds" not in spec
        assert "patience_seconds" not in spec


def test_campaign_config_uses_protocol_stopping_regime():
    protocol, _ = _protocol_document()
    args = SimpleNamespace(
        storage="resident", eva_checkpoint_seconds=300.0, threads=32,
        rounding_checkpoint_rounds=10, rounding_checkpoint_seconds=30.0,
        rounding_max_seconds=None, patience_iterations=None,
        patience_seconds=None, biqmac_max_seconds=None,
    )
    for benchmark in ("gset", "snap_dimacs10"):
        _, rounding = _build_configs(benchmark, args, protocol)
        assert rounding.regime == "patience"
        assert rounding.iteration_patience == (100 if benchmark == "gset" else 10)
        assert rounding.max_rounds == (1000 if benchmark == "gset" else 500000)


def test_iteration_only_regime_ignores_wall_clock_budget():
    graph = Graph.from_edges(
        4,
        np.asarray([0, 0, 1, 2]),
        np.asarray([1, 2, 3, 3]),
        np.ones(4),
    )
    factor = np.asarray(
        [[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0], [0.0, -1.0]],
        dtype=np.float32,
    )
    initial = np.asarray([1.0, 0.0])
    config = RoundingConfig(
        regime="patience", iteration_patience=100, max_rounds=1,
        wall_seconds=1e-12, workers=1, checkpoint_every_rounds=1,
    )
    trace, _, receipt = run_rounding(
        graph, factor, "gw", initial,
        np.random.Generator(np.random.PCG64(101)),
        np.random.Generator(np.random.PCG64(202)),
        config,
    )
    assert receipt["stop_reason"] == "iteration_limit"
    assert receipt["rounds"] == 1
    assert len(trace["iteration"]) == 2

def test_gset_gw_ignores_patience_but_snap_retains_it():
    protocol, _ = _protocol_document()
    assert protocol["rounding"]["gset"]["gw_patience_enabled"] is False
    assert protocol["rounding"]["snap_dimacs10"].get("gw_patience_enabled", True) is True
