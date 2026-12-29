"""Graph-selection wrapper preserves the shared full-cohort identity."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("graph_program", Path(__file__).resolve().parents[1] / "program.py")
program = importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)


def test_gset_selection_is_not_a_campaign_subset():
    plan = program.graph_plan(program.parse_args(["-G1", "-G2", "-G31", "--dry-run"]))
    assert plan["campaign_graphs"] == "all"
    assert plan["campaign_id"] == "experiment002"
    assert plan["seed_ids"] == list(range(31))
    assert plan["master_seed"] == 2026
    assert plan["threads"] == 32
    assert plan["trajectories_per_graph"] == 186
    assert plan["methods"] == ["gw", "kmeans_nm", "hs", "chs", "phs32", "phs96"]
    assert [g["name"] for g in plan["graphs"]] == ["G1", "G2", "G31"]
    assert [g["worker_index"] for g in plan["graphs"]] == [0, 1, 6]
    assert plan["publication_branch"] == "main"


def test_snap_selection_and_all():
    plan = program.graph_plan(program.parse_args(["--snap", "amazon", "dblp", "youtube"]))
    assert plan["campaign_id"] == "experiment001"
    assert plan["benchmark"] == "snap_dimacs10"
    assert [g["name"] for g in plan["graphs"]] == ["amazon", "dblp", "youtube"]
    assert len(program.graph_plan(program.parse_args(["--snap", "all"]))["graphs"]) == 15


def test_graph_worker_id_independent_of_batch():
    one = program.graph_plan(program.parse_args(["-G2"]))
    two = program.graph_plan(program.parse_args(["-G1", "-G2"]))
    assert one["graphs"][0] == two["graphs"][1]


def test_invalid_selection_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        program.graph_plan(program.parse_args(["-G999"]))
    with pytest.raises(SystemExit):
        program.parse_args(["-G1", "--snap", "amazon"])
    with pytest.raises(ValueError, match="all alone"):
        program.graph_plan(program.parse_args(["all", "-G1"]))
    with pytest.raises(SystemExit):
        program.parse_args(["--seeds", "1"])


def test_dry_run_does_not_execute(monkeypatch, capsys):
    monkeypatch.setattr(program, "configure_process", lambda: None)
    monkeypatch.setattr(program, "run_plan", lambda plan: pytest.fail("dry run must not execute"))
    assert program.main(["-G1", "--dry-run"]) == 0
    assert '"trajectories_per_graph": 186' in capsys.readouterr().out
