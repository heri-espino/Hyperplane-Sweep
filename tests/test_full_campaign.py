"""Freeze complete coverage and common runtime admission for the full cohort."""
import pytest

from hyperplane_sweep.execution.full_campaign import (
    LABELS, validated_assignments, reference_runtime, validate_reference_runtime,
    worker_arguments, CAMPAIGN_ID,
)
from hyperplane_sweep.execution.publishing import gset_integration_paths


def test_every_registered_graph_assigned_once():
    rows = validated_assignments()
    assert len(rows) == len(LABELS) == 10
    assert sum(len(r["gset"]) for r in rows) == 71
    assert sum(len(r["snap_dimacs10"]) for r in rows) == 15
    for row in rows:
        for benchmark in ("gset", "snap_dimacs10"):
            for graph in row[benchmark]:
                receipt, target = gset_integration_paths(benchmark, CAMPAIGN_ID, graph)
                assert target.endswith("/" + graph)
                assert receipt.endswith("/" + graph + ".json")
                args = worker_arguments(benchmark, graph, row["label"], "runs")
                assert args.seeds == 31 and args.master_seed == 2026 and args.threads == 32
                assert args.graphs == graph and args.gset_integration
                assert not args.fetch_missing


def test_reference_lock_mismatch_is_hard_failure():
    expected = reference_runtime()
    assert validate_reference_runtime(expected) == expected
    for key in expected:
        with pytest.raises(ValueError, match="Reference runtime mismatch"):
            validate_reference_runtime({**expected, key: "different"})
