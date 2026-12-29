import json
from pathlib import Path

import numpy as np
import pytest

from hyperplane_sweep import Graph, EVAConfig, RoundingConfig, run_rounding
from hyperplane_sweep.benchmarks.persistence import save_rounding_checkpoint, load_rounding_checkpoint, sha256
from hyperplane_sweep.benchmarks.runner import run_graph
from hyperplane_sweep.benchmarks.verification import verify_graph, verify_campaign
from hyperplane_sweep.benchmarks.registry import GraphRecord, ROOT
from hyperplane_sweep.objective import cut_weight
from hyperplane_sweep.provenance import collect_hardware
from hyperplane_sweep.rounding import METHODS


def tiny_graph():
    return Graph.from_edges(
        6,
        np.array([0, 0, 1, 1, 2, 2]),
        np.array([3, 4, 4, 5, 3, 5]),
        np.ones(6),
    )


def test_rounding_checkpoint_resume_is_deterministic(tmp_path):
    graph = tiny_graph()
    rng = np.random.default_rng(44)
    y = rng.normal(size=(graph.n, 4))
    y /= np.linalg.norm(y, axis=1)[:, None]
    initial = np.random.default_rng(45).normal(size=4)
    config = RoundingConfig(iteration_patience=3, max_rounds=8, checkpoint_every_rounds=1)
    identity = {"graph": graph.digest(), "method": "hs", "test": "resume"}
    folder = tmp_path / "checkpoint"

    proposal = np.random.Generator(np.random.PCG64(101))
    fallback = np.random.Generator(np.random.PCG64(202))

    class SimulatedInterruption(Exception):
        pass

    def interrupt_after_checkpoint(state):
        save_rounding_checkpoint(folder, state, identity)
        raise SimulatedInterruption()

    with pytest.raises(SimulatedInterruption):
        run_rounding(graph, y, "hs", initial, proposal, fallback, config,
                     checkpoint_callback=interrupt_after_checkpoint)

    restored = load_rounding_checkpoint(folder, identity)
    resumed = run_rounding(
        graph, y, "hs", initial,
        np.random.Generator(np.random.PCG64(101)),
        np.random.Generator(np.random.PCG64(202)),
        config, resume_state=restored,
    )
    uninterrupted = run_rounding(
        graph, y, "hs", initial,
        np.random.Generator(np.random.PCG64(101)),
        np.random.Generator(np.random.PCG64(202)),
        config,
    )
    np.testing.assert_array_equal(resumed[1], uninterrupted[1])
    np.testing.assert_array_equal(resumed[0]["best"], uninterrupted[0]["best"])
    assert resumed[2]["best_cut"] == uninterrupted[2]["best_cut"]
    assert resumed[2]["directions"] == uninterrupted[2]["directions"]
    assert "round_wall_ns" in resumed[0] and "candidate_partition_sha256" in resumed[0]
    assert resumed[2]["finished_at_utc"] and resumed[2]["stop_reason"]


def test_terminal_stable_label_checkpoint_resumes_without_extra_round(tmp_path):
    graph = tiny_graph()
    y = np.asarray([[1.0, 0.0], [1.0, 0.1], [-1.0, 0.0], [-1.0, -0.1], [0.0, 1.0], [0.0, -1.0]])
    y /= np.linalg.norm(y, axis=1)[:, None]
    normal = np.asarray([1.0, 0.0])
    identity = {"test": "terminal-stable-label"}
    folder = tmp_path / "terminal-checkpoint"
    config = RoundingConfig(max_rounds=20, checkpoint_every_rounds=1)

    def save(state):
        save_rounding_checkpoint(folder, state, identity)

    original = run_rounding(
        graph, y, "kmeans_nm", normal,
        np.random.Generator(np.random.PCG64(1201)),
        np.random.Generator(np.random.PCG64(1202)),
        config, checkpoint_callback=save,
    )
    restored = load_rounding_checkpoint(folder, identity)
    replayed = run_rounding(
        graph, y, "kmeans_nm", normal,
        np.random.Generator(np.random.PCG64(999)),
        np.random.Generator(np.random.PCG64(998)),
        config, resume_state=restored,
    )
    assert original[2]["stop_reason"] == "stable_labels"
    assert replayed[2]["stop_reason"] == "stable_labels"
    assert replayed[2]["rounds"] == original[2]["rounds"]
    np.testing.assert_array_equal(replayed[1], original[1])


def test_top_of_loop_terminal_checkpoint_resumes_without_extra_round(tmp_path):
    graph = tiny_graph()
    y = np.random.default_rng(1401).normal(size=(graph.n, 4))
    y /= np.linalg.norm(y, axis=1)[:, None]
    normal = np.random.default_rng(1402).normal(size=4)
    normal /= np.linalg.norm(normal)
    identity = {"test": "terminal-iteration-limit"}
    folder = tmp_path / "round-limit-checkpoint"
    config = RoundingConfig(max_rounds=1, iteration_patience=100, checkpoint_every_rounds=100)

    def save(state):
        save_rounding_checkpoint(folder, state, identity)

    original = run_rounding(
        graph, y, "gw", normal,
        np.random.Generator(np.random.PCG64(1403)),
        np.random.Generator(np.random.PCG64(1404)),
        config, checkpoint_callback=save,
    )
    restored = load_rounding_checkpoint(folder, identity)
    replayed = run_rounding(
        graph, y, "gw", normal,
        np.random.Generator(np.random.PCG64(9991)),
        np.random.Generator(np.random.PCG64(9992)),
        config, resume_state=restored,
    )
    assert original[2]["stop_reason"] == "iteration_limit"
    assert replayed[2]["stop_reason"] == "iteration_limit"
    assert original[2]["rounds"] == replayed[2]["rounds"] == 1
    np.testing.assert_array_equal(original[1], replayed[1])


def test_end_to_end_graph_run_and_independent_verification(tmp_path):
    graph_path = tmp_path / "tiny.txt"
    graph_path.write_text("6 6\n1 4 1\n1 5 1\n2 5 1\n2 6 1\n3 4 1\n3 6 1\n", encoding="ascii")
    graph = Graph.from_gset(graph_path)
    record = GraphRecord(
        benchmark="gset", dataset_id=1, graph_id=1, name="tiny",
        path=str(graph_path), format="gset", raw_sha256=sha256(graph_path),
    )
    root = tmp_path / "run" / "graphs" / "g001-tiny"
    coverage = run_graph(
        graph, root, 1, 1, 2,
        EVAConfig(backend="cpu", require_cuda=False, min_sweeps=5, objective_window=3, max_sweeps=100),
        RoundingConfig(iteration_patience=3, max_rounds=8, workers=2, checkpoint_every_rounds=1),
        master=2026, benchmark="gset", seed_ids=[0, 1], graph_name="tiny",
        raw_sha256=sha256(graph_path), protocol_sha256="test-protocol",
    )
    assert coverage["status"] == "complete"
    assert coverage["completed"] == 2 * len(METHODS)

    # A completed resume must verify and skip all completed method receipts.
    resumed = run_graph(
        graph, root, 1, 1, 2,
        EVAConfig(backend="cpu", require_cuda=False, min_sweeps=5, objective_window=3, max_sweeps=100),
        RoundingConfig(iteration_patience=3, max_rounds=8, workers=2, checkpoint_every_rounds=1),
        master=2026, resume=True, benchmark="gset", seed_ids=[0, 1],
        graph_name="tiny", raw_sha256=sha256(graph_path), protocol_sha256="test-protocol",
    )
    assert resumed["completed"] == 2 * len(METHODS)
    verified = verify_graph(root, record.to_dict(), 2, [0, 1])
    assert verified["status"] == "passed", verified["errors"]
    replayed = verify_graph(root, record.to_dict(), 2, [0, 1], replay_seed_ids=[0])
    assert replayed["status"] == "passed", replayed["errors"]
    assert replayed["replayed_trajectories"] == len(METHODS)


def test_hardware_inventory_has_required_fields():
    info = collect_hardware()
    assert info["cpu"]["model"]
    assert info["memory"]["total_bytes"] > 0
    assert "gpu" in info
    assert "platform" in info


def test_campaign_orchestrator_creates_auditable_run(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import hyperplane_sweep.execution.campaign as campaign

    graph_path = tmp_path / "G1.txt"
    graph_path.write_text("6 6\n1 4 1\n1 5 1\n2 5 1\n2 6 1\n3 4 1\n3 6 1\n", encoding="ascii")
    record = GraphRecord(
        benchmark="gset", dataset_id=1, graph_id=1, name="G1",
        path=str(graph_path), format="gset", raw_sha256=sha256(graph_path),
        reference_registry_path="data/benchmarks/references/gset-reference-values.csv",
        reference_registry_sha256=sha256(ROOT / "data/benchmarks/references/gset-reference-values.csv"),
    )
    monkeypatch.setattr(campaign, "resolve_graphs", lambda benchmark, selection: [record])
    import hyperplane_sweep.eva.backend_selection as backend_selection
    import hyperplane_sweep.eva.cuda_backend as cuda_backend
    from hyperplane_sweep.eva.cpu_backend import update_rows
    monkeypatch.setattr(backend_selection, "require_physical_cuda", lambda: {"cuda_available": True, "test_device": True})
    monkeypatch.setattr(backend_selection, "_cuda_preflight", lambda graph, cfg: {
        "cuda_available": True, "cuda_is_physical": True, "device_name": "Test NVIDIA GPU",
        "compute_capability": "8.9", "free_device_bytes": 16 * 1024**3,
        "total_device_bytes": 24 * 1024**3, "cuda_preflight": "passed",
        "estimated_device_bytes": 1024, "safety_reserve_bytes": 256 * 1024**2,
    })
    class TestCudaBackend:
        def __init__(self, workspace_bytes): self.workspace_bytes = workspace_bytes
        def begin_sweep(self, adjacency, factor, color_groups): pass
        def update(self, adjacency, factor, rows):
            return update_rows(adjacency.indptr, adjacency.indices, adjacency.data, factor, rows)
        def end_sweep(self, factor): pass
    monkeypatch.setattr(cuda_backend, "CUDABackend", TestCudaBackend)
    args = SimpleNamespace(
        benchmark="gset", graphs="G1", fetch_missing=False, seeds=1, threads=2,
        master_seed=2026, output_base=tmp_path / "results", run_dir=None,
        resume=False, storage="resident", eva_checkpoint_seconds=300.0,
        rounding_checkpoint_rounds=1, rounding_checkpoint_seconds=30.0,
        rounding_max_seconds=0.01, patience_iterations=None,
        patience_seconds=None, biqmac_max_seconds=300.0,
        monitor_interval_seconds=0.1,
    )
    result = campaign.run_campaign(args)
    run_dir = Path(result["run_dir"])
    assert result["status"] == "complete", result
    assert result["verification"] == "passed"
    for filename in ("experiment_manifest.json", "dataset_manifest.json", "dataset_registry.csv",
                     "reference_registry.csv", "protocol.yaml", "hardware.json", "environment.json",
                     "environment-lock.txt", "experiment_manifest.sha256",
                     "execution.json", "resource_usage.json", "verification.json", "events.jsonl",
                     "events.jsonl.sha256", "artifact_manifest.json"):
        assert (run_dir / filename).is_file(), filename
    assert (run_dir / "graphs/g001-G1/seed-000/seed.json").is_file()
    assert not (run_dir / "graphs/g001-G1/seed-031").exists()
    assert (run_dir / "reports/trajectories.csv").is_file()
    artifact_entries = json.loads((run_dir / "artifact_manifest.json").read_text())["artifacts"]
    assert "experiment_manifest.sha256" not in {item["path"] for item in artifact_entries}
    resume_args = SimpleNamespace(**vars(args))
    resume_args.resume = True
    resume_args.run_dir = run_dir
    resumed = campaign.run_campaign(resume_args)
    assert resumed["status"] == "complete", resumed
    assert resumed["verification"] == "passed"
    (run_dir / "experiment_manifest.sha256").write_text("0" * 64, encoding="utf-8")
    assert verify_campaign(run_dir)["status"] == "failed"
    assert not (run_dir / ".campaign.lock").exists()


def test_combined_patience_requires_iteration_and_elapsed_time_thresholds(monkeypatch):
    graph = Graph.from_edges(4, np.asarray([0, 1], dtype=np.int64),
                             np.asarray([1, 2], dtype=np.int64), np.asarray([0.0, 0.0], dtype=np.float64))
    y = np.random.default_rng(61).normal(size=(graph.n, 3))
    y /= np.linalg.norm(y, axis=1)[:, None]
    result = run_rounding(
        graph, y, "gw", np.random.default_rng(62).normal(size=3),
        np.random.Generator(np.random.PCG64(63)),
        np.random.Generator(np.random.PCG64(64)),
        RoundingConfig(regime="combined_patience", iteration_patience=2,
                       patience_seconds=0.00001, wall_seconds=0.5, max_rounds=1000,
                       workers=1),
    )
    assert result[2]["stop_reason"] == "combined_patience"
    assert result[2]["rounds"] >= 2
    assert result[2]["stagnation_seconds_at_stop"] >= 0.00001
    assert cut_weight(graph, result[1]) == result[2]["best_cut"]


def test_equal_wall_time_budget_stops_at_round_boundary():
    graph = tiny_graph()
    y = np.random.default_rng(901).normal(size=(graph.n, 4))
    y /= np.linalg.norm(y, axis=1)[:, None]
    result = run_rounding(
        graph, y, "gw", np.random.default_rng(902).normal(size=4),
        np.random.Generator(np.random.PCG64(903)),
        np.random.Generator(np.random.PCG64(904)),
        RoundingConfig(regime="time", wall_seconds=1e-3, max_rounds=100),
    )
    assert result[2]["stop_reason"] == "wall_limit"
    assert result[2]["rounds"] >= 1
    assert result[2]["stop_overshoot_ns"] >= 0
    assert result[2]["trace_wall_ns"] <= result[2]["algorithm_wall_ns"]
    assert result[2]["iteration_wall_ns_sum"] <= result[2]["trace_wall_ns"]
    assert result[2]["iteration_cpu_ns_sum"] <= result[2]["trace_cpu_ns"]


def test_artifact_manifest_detects_tampering(tmp_path):
    from hyperplane_sweep.benchmarks.persistence import build_artifact_manifest
    from hyperplane_sweep.benchmarks.verification import _verify_artifact_manifest
    (tmp_path / "raw.txt").write_text("original", encoding="utf-8")
    build_artifact_manifest(tmp_path)
    assert _verify_artifact_manifest(tmp_path, []) == "passed"
    (tmp_path / "raw.txt").write_text("tampered", encoding="utf-8")
    errors = []
    assert _verify_artifact_manifest(tmp_path, errors) == "failed"
    assert any("checksum mismatch" in error for error in errors)


def test_biqmac_default_dry_run_does_not_require_downloaded_catalog(capsys):
    from hyperplane_sweep.benchmarks.cli import main
    assert main(["run", "--benchmark", "biqmac", "--graphs", "all", "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["seed_count"] == 31
    assert payload["seed_ids"] == list(range(31))
    assert payload["graph_count"] == 178
    assert payload["expected_trajectories"] == 178 * 31 * 6
    assert payload["stopping_policy"]["regime"] == "published_optimum_or_time_limit"
    assert payload["stopping_policy"]["published_reference_hit_is_not_certificate"] is True
    assert payload["stopping_policy"]["reference_target_tolerance"] == 1e-6
    assert payload["stopping_policy"]["maximum_seconds"] == 300
    assert main(["run", "--benchmark", "biqmac", "--graphs", "all",
                 "--seed-ids", "0,15,30", "--dry-run"]) == 0
    subset = json.loads(capsys.readouterr().out)
    assert subset["seed_ids"] == [0, 15, 30]
    assert subset["expected_trajectories"] == 178 * 3 * 6


def test_campaign_lock_rejects_concurrent_writer(tmp_path):
    from hyperplane_sweep.execution.campaign import CampaignLock
    first = CampaignLock(tmp_path)
    first.__enter__()
    try:
        with pytest.raises(RuntimeError, match="locked"):
            CampaignLock(tmp_path).__enter__()
    finally:
        first.__exit__(None, None, None)
    assert not (tmp_path / ".campaign.lock").exists()


def test_verified_certified_optimum_stops_immediately():
    graph = tiny_graph()
    rng = np.random.default_rng(71)
    y = rng.normal(size=(graph.n, 4))
    y /= np.linalg.norm(y, axis=1)[:, None]
    initial = np.random.default_rng(72).normal(size=4)
    from hyperplane_sweep.rounding.geometry import unit
    from hyperplane_sweep.objective import cut_weight
    initial_labels = (y @ unit(initial) > 0).astype(np.uint8)
    target = cut_weight(graph, initial_labels)
    result = run_rounding(
        graph, y, "gw", initial,
        np.random.Generator(np.random.PCG64(73)),
        np.random.Generator(np.random.PCG64(74)),
        RoundingConfig(certified_optimum=target),
    )
    assert result[2]["stop_reason"] == "certified_optimum"
    assert result[2]["rounds"] == 0


def test_campaign_rejects_start_count_above_active_protocol(tmp_path):
    from types import SimpleNamespace
    import hyperplane_sweep.execution.campaign as campaign

    args = SimpleNamespace(
        benchmark="gset", graphs="G1", fetch_missing=False, seeds=32,
        threads=1, master_seed=2026, output_base=tmp_path / "results",
        run_dir=None, resume=False, storage="resident",
        eva_checkpoint_seconds=300.0, rounding_checkpoint_rounds=10,
        rounding_checkpoint_seconds=30.0, rounding_max_seconds=1000.0,
        patience_iterations=None, patience_seconds=None,
        biqmac_max_seconds=300.0, monitor_interval_seconds=1.0,
    )
    with pytest.raises(ValueError, match="protocol-v5 permits 1 to 31"):
        campaign.run_campaign(args)


def test_campaign_cuda_gate_fails_before_output_or_fetch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import hyperplane_sweep.eva.backend_selection as backend_selection
    import hyperplane_sweep.execution.campaign as campaign

    def fail_cuda():
        raise RuntimeError("physical NVIDIA CUDA GPU required")

    monkeypatch.setattr(backend_selection, "require_physical_cuda", fail_cuda)
    args = SimpleNamespace(
        benchmark="gset", graphs="G1", fetch_missing=True, seeds=1, threads=1,
        master_seed=2026, output_base=tmp_path / "must-not-exist", run_dir=None,
        resume=False, storage="resident", eva_checkpoint_seconds=300.0,
        rounding_checkpoint_rounds=10, rounding_checkpoint_seconds=30.0,
        rounding_max_seconds=None, patience_iterations=None, patience_seconds=None,
        biqmac_max_seconds=None, monitor_interval_seconds=1.0,
    )
    with pytest.raises(RuntimeError, match="physical NVIDIA CUDA GPU required"):
        campaign.run_campaign(args)
    assert not args.output_base.exists()
