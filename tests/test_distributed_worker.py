import subprocess
from pathlib import Path
from types import SimpleNamespace

from hyperplane_sweep.benchmarks.registry import GraphRecord, ROOT
import hyperplane_sweep.execution.worker as worker
import hyperplane_sweep.execution.campaign as campaign
from hyperplane_sweep.benchmarks.persistence import sha256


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
    (repo / "configs/datasets").mkdir(parents=True)
    (repo / "configs/datasets/gset.csv").write_text("id,name\n1,tiny\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    git(repo, "branch", "-M", "main")
    git(repo, "push", "-u", "origin", "main")
    return repo


def test_campaign_identity_ignores_worker_local_snap_archive_metadata(monkeypatch):
    from dataclasses import dataclass, replace

    @dataclass
    class Config:
        name: str

    monkeypatch.setattr(
        worker, "_build_configs",
        lambda *args: (Config("eva"), Config("rounding")),
    )
    monkeypatch.setattr(worker, "source_fingerprint", lambda: "source-fingerprint")
    monkeypatch.setattr(worker, "_git_source_state", lambda root: {
        "commit": "a" * 40, "branch": "test", "working_tree_clean": True,
    })
    monkeypatch.setattr(worker, "_registry_identity", lambda benchmark: {
        "path": "configs/datasets/snap_dimacs10.csv", "sha256": "b" * 64,
    })

    original = GraphRecord(
        "snap_dimacs10", 2, 1, "adaptive",
        "data/cache/snap_dimacs10/adaptive.mtx", "matrix_market",
        expected_n=100, expected_m=200, raw_sha256="c" * 64,
        metadata={
            "collection": "DIMACS10",
            "matrix": "adaptive",
            "eva_rank": 100,
            "archive_sha256": "d" * 64,
            "canonical_graph_sha256": "e" * 64,
        },
    )
    other_vm_cache = replace(
        original,
        raw_sha256="f" * 64,
        metadata={
            **original.metadata,
            "archive_sha256": "1" * 64,
            "canonical_graph_sha256": "2" * 64,
        },
    )
    args = SimpleNamespace(
        benchmark="snap_dimacs10", campaign_id="experiment008",
        worker_count=10, master_seed=2026,
    )
    protocol = {"protocol_id": "hyperplane-sweep-protocol-v11"}
    protocol_raw = b"frozen protocol v11"
    seeds = list(range(31))

    first, first_identity = worker._campaign_document(
        args, [original], protocol, protocol_raw, seeds, capture_runtime=False,
    )
    second, second_identity = worker._campaign_document(
        args, [other_vm_cache], protocol, protocol_raw, seeds, capture_runtime=False,
    )

    assert first_identity == second_identity
    assert first["selected_graphs"] == second["selected_graphs"]
    metadata = first["selected_graphs"][0]["metadata"]
    assert metadata["collection"] == "DIMACS10"
    assert metadata["matrix"] == "adaptive"
    assert metadata["eva_rank"] == 100
    assert "archive_sha256" not in metadata
    assert "canonical_graph_sha256" not in metadata

def test_worker_publishes_one_complete_graph_and_skips_it_after_local_reset(tmp_path, monkeypatch):
    graph_file = tmp_path / "tiny.txt"
    graph_file.write_text("6 6\n1 4 1\n1 5 1\n2 5 1\n2 6 1\n3 4 1\n3 6 1\n", encoding="ascii")
    record = GraphRecord(
        "gset", 1, 1, "tiny", str(graph_file), "gset", raw_sha256=sha256(graph_file),
        reference_registry_path="data/benchmarks/references/gset-reference-values.csv",
        reference_registry_sha256=sha256(ROOT / "data/benchmarks/references/gset-reference-values.csv"),
    )
    repo = make_remote(tmp_path)
    monkeypatch.setattr(worker, "ROOT", repo)
    monkeypatch.setattr(worker, "resolve_graphs", lambda benchmark, graphs: [record])
    monkeypatch.setattr(campaign, "resolve_graphs", lambda benchmark, graphs: [record])
    monkeypatch.setattr(worker, "require_physical_cuda", lambda: {"cuda_available": True, "test_device": True})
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
        benchmark="gset", graphs="all", campaign_id="experiment001", worker_id="vm01",
        worker_index=0, worker_count=10, max_graphs=1, seeds=31, seed_ids="0",
        master_seed=2026, threads=1,
        storage="resident", local_root=tmp_path / "runs", remote="origin",
        branch="main", base_branch="main", fetch_missing=False, dry_run=False,
        eva_checkpoint_seconds=30.0, rounding_checkpoint_rounds=1,
        rounding_checkpoint_seconds=0.01, rounding_max_seconds=None,
        patience_iterations=None, patience_seconds=None, biqmac_max_seconds=2.0,
        monitor_interval_seconds=0.01, allow_non_github_remote=True,
    )
    first = worker.run_worker(args)
    assert first["published_this_invocation"]
    assert first["published_this_invocation"][0]["status"] == "published"

    # Simulate total loss of VM-local state. The remote completion is durable.
    import shutil
    shutil.rmtree(args.local_root)
    second = worker.run_worker(args)
    assert second["skipped_already_published"] == ["tiny"]
    assert second["published_this_invocation"] == []

    status = worker.remote_campaign_status(SimpleNamespace(
        benchmark="gset", graphs="all", campaign_id="experiment001",
        remote="origin", branch="main", base_branch="main", allow_non_github_remote=True,
    ))
    assert status["completed"] == status["expected"] == 1
    assert status["source_commit_sha"]
    assert status["total_graph_bundle_bytes"] > 0
    assert status["graphs"][0]["published_at_utc"]

    (repo / "README.md").write_text("dirty source\n")
    import pytest
    with pytest.raises(RuntimeError, match="clean source working tree"):
        worker.run_worker(args)


def test_worker_cuda_gate_fails_before_resolving_or_fetching_graphs(monkeypatch):
    import pytest
    def fail_cuda():
        raise RuntimeError("physical NVIDIA CUDA GPU required")
    monkeypatch.setattr(worker, "require_physical_cuda", fail_cuda)
    with pytest.raises(RuntimeError, match="physical NVIDIA CUDA GPU required"):
        worker.run_worker(SimpleNamespace(campaign_id="experiment001", dry_run=False, threads=1))



def test_worker_rejects_noncanonical_worker_count():
    import pytest

    args = SimpleNamespace(
        benchmark="gset", graphs="G1", campaign_id="experiment001",
        worker_id="vm-test", worker_index=0, worker_count=6,
        max_graphs=1, seeds=1, seed_ids="0", master_seed=2026,
        threads=1, storage="resident", local_root="runs", remote="origin",
        branch="main", base_branch="main", fetch_missing=False, dry_run=True,
    )
    with pytest.raises(ValueError, match="requires exactly 10 workers"):
        worker.run_worker(args)
