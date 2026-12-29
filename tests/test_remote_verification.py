import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hyperplane_sweep import Graph, EVAConfig, RoundingConfig
from hyperplane_sweep.benchmarks.registry import GraphRecord
from hyperplane_sweep.benchmarks.runner import run_graph
from hyperplane_sweep.benchmarks.verification import verify_graph
from hyperplane_sweep.benchmarks.persistence import atomic_json, sha256
from hyperplane_sweep.execution.publishing import (
    GitHubPublisher, build_graph_bundle, make_graph_identity, graph_result_path,
)
import hyperplane_sweep.execution.remote_verification as remote_verification


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout.strip()


def make_remote(tmp_path):
    remote = tmp_path / "remote.git"
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(["git", "clone", str(remote), str(repo)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    (repo / "README.md").write_text("test\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    git(repo, "branch", "-M", "main")
    git(repo, "push", "-u", "origin", "main")
    return repo


def test_published_bundle_can_be_independently_score_verified(tmp_path, monkeypatch):
    graph_file = tmp_path / "tiny.txt"
    graph_file.write_text("6 6\n1 4 1\n1 5 1\n2 5 1\n2 6 1\n3 4 1\n3 6 1\n", encoding="ascii")
    graph = Graph.from_gset(graph_file)
    record = GraphRecord("gset", 1, 1, "tiny", str(graph_file), "gset", raw_sha256=sha256(graph_file))
    local = tmp_path / "local-campaign"
    graph_rel = "graphs/g001-tiny"
    graph_root = local / graph_rel
    coverage = run_graph(
        graph, graph_root, 1, 1, 1,
        EVAConfig(backend="cpu", require_cuda=False, min_sweeps=5, objective_window=3, max_sweeps=100),
        RoundingConfig(iteration_patience=2, max_rounds=5, workers=1),
        master=2026, benchmark="gset", seed_ids=[0], graph_name="tiny",
        raw_sha256=sha256(graph_file), protocol_sha256="protocol-test",
    )
    assert coverage["status"] == "complete"
    verification = verify_graph(graph_root, record.to_dict(), 1, [0])
    assert verification["status"] == "passed", verification["errors"]

    repo = make_remote(tmp_path / "git")
    source_commit = git(repo, "rev-parse", "HEAD")

    # Minimal campaign-level evidence copied into each graph publication.
    for filename, content in {
        "protocol.yaml": "protocol_id: protocol-test\n",
        "dataset_manifest.json": "{}\n",
        "hardware.json": "{}\n", "hardware_final.json": "{}\n",
        "environment.json": json.dumps({"git": {"commit": source_commit, "working_tree_clean": True}}) + "\n", "environment-lock.txt": "",
        "execution.json": "{}\n", "resource_usage.json": "{}\n",
        "events.jsonl": "{}\n", "events.jsonl.sha256": "",
    }.items():
        (local / filename).write_text(content, encoding="utf-8")
    (local / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    (local / "reports").mkdir()
    (local / "reports/trajectories.csv").write_text("seed_id,method\n0,gw\n")
    (local / "reports/graph_method_summary.csv").write_text("graph,method\ntiny,gw\n")

    campaign_payload = {
        "schema_version": 1, "campaign_id": "experiment001", "benchmark": "gset",
        "protocol_id": "protocol-test", "protocol_sha256": "protocol-test",
        "source_fingerprint_sha256": json.loads((graph_root / "identity.json").read_text())["source_sha256"],
        "source_commit_sha": source_commit, "source_working_tree_clean": True,
        "dataset_registry": {"path": "test.csv", "sha256": "registry"},
        "selected_graphs": [{"graph_id": 1, "name": "tiny"}], "seed_ids": [0], "master_seed": 2026,
        "methods": ["gw", "kmeans_nm", "hs", "chs", "phs32", "phs96"],
        "eva_config_requested": {}, "rounding_config": {},
        "rank_policy": {}, "backend_policy": {}, "storage_policy": "local factor",
        "worker_count": 8,
    }
    campaign_identity = hashlib.sha256(json.dumps(campaign_payload, sort_keys=True,
                                                   separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    campaign_doc = {**campaign_payload, "campaign_identity_sha256": campaign_identity,
                    "created_at_utc": "2026-01-01T00:00:00+00:00"}

    graph_meta = json.loads((graph_root / "graph.json").read_text())
    graph_identity = make_graph_identity(
        campaign_identity, "gset", 1, "tiny", sha256(graph_file), graph.digest(),
        "protocol-test", [0], 2026,
        ["gw", "kmeans_nm", "hs", "chs", "phs32", "phs96"],
    )
    bundle = tmp_path / "bundle"
    completion = build_graph_bundle(
        local, graph_rel, bundle, campaign_id="experiment001", worker_id="vm-test",
        worker_index=0, worker_count=8, verification=verification,
        campaign_identity_sha256=campaign_identity,
        graph_identity_sha256=graph_identity,
    )
    assert completion["verification_status"] == "passed"

    publisher = GitHubPublisher(repo, branch="main", allow_non_github_remote=True)
    publisher.ensure_campaign_manifest("results/gset/experiment001/campaign.json", campaign_doc)
    target = graph_result_path("gset", "experiment001", 1, "tiny")
    publisher.publish_graph_bundle(bundle, target, graph_identity)

    monkeypatch.setattr(remote_verification, "ROOT", repo)
    monkeypatch.setattr(remote_verification, "resolve_graphs", lambda benchmark, graph: [record])
    import hyperplane_sweep.eva.backend_selection as backend_selection
    monkeypatch.setattr(backend_selection, "require_physical_cuda", lambda: {"cuda_available": True, "test_device": True})
    args = SimpleNamespace(
        benchmark="gset", campaign_id="experiment001", graph="tiny", remote="origin",
        branch="main", base_branch="main", local_root=tmp_path / "verify",
        output=tmp_path / "verified.json", recompute_eva=True, replay=True,
        replay_seeds=None, allow_non_github_remote=True,
    )
    result = remote_verification.verify_published_graph(args)
    assert result["status"] == "passed", result["errors"]
    assert result["trajectory_count"] == 6

    # Full EVA replay must run from the exact pinned source commit.
    (repo / "README.md").write_text("different source commit\n")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "different source commit")
    changed_source = remote_verification.verify_published_graph(args)
    assert changed_source["status"] == "failed"
    assert any("pinned source commit" in error for error in changed_source["errors"])
