import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hyperplane_sweep.execution.publishing import (
    GitHubPublisher, PublicationError, assign_static_shard,
    verify_artifact_manifest,
)
from hyperplane_sweep.benchmarks.persistence import atomic_json, sha256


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
    (repo / "README.md").write_text("test repo\n", encoding="utf-8")
    git(repo, "add", "README.md")
    git(repo, "commit", "-m", "initial")
    git(repo, "branch", "-M", "main")
    git(repo, "push", "-u", "origin", "main")
    return remote, repo


def make_bundle(root: Path, identity: str, payload: str):
    root.mkdir(parents=True)
    (root / "trace.txt").write_text(payload, encoding="utf-8")
    manifest = {"schema_version": 1, "algorithm": "SHA-256", "artifact_count": 1,
                "total_size_bytes": (root / "trace.txt").stat().st_size,
                "artifacts": [{"path": "trace.txt", "size_bytes": (root / "trace.txt").stat().st_size,
                               "sha256": sha256(root / "trace.txt")}]}
    atomic_json(root / "artifact_manifest.json", manifest)
    atomic_json(root / "COMPLETED.json", {
        "status": "complete", "graph_identity_sha256": identity,
        "verification_status": "passed",
        "artifact_manifest_sha256": sha256(root / "artifact_manifest.json"),
    })
    verify_artifact_manifest(root, json.loads((root / "COMPLETED.json").read_text()))
    return root


def test_round_robin_worker_assignment_is_deterministic():
    records = list(range(17))
    shards = [assign_static_shard(records, i, 8) for i in range(8)]
    assert shards == [records[i::8] for i in range(8)]
    assert sorted(x for shard in shards for x in shard) == records
    assert len(set(x for shard in shards for x in shard)) == len(records)


def test_graph_publication_is_immutable_and_idempotent(tmp_path):
    _, repo = make_remote(tmp_path)
    publisher = GitHubPublisher(repo, branch="main", allow_non_github_remote=True)
    campaign = {"campaign_identity_sha256": "campaign-abc", "benchmark": "gset"}
    result = publisher.ensure_campaign_manifest("results/gset/experiment001/campaign.json", campaign)
    assert result["status"] == "published"

    bundle = make_bundle(tmp_path / "bundle", "graph-abc", "trace evidence\n")
    target = "results/gset/experiment001/graphs/g001-G1"
    first = publisher.publish_graph_bundle(bundle, target, "graph-abc")
    assert first["status"] == "published"
    assert publisher.is_graph_published(target, "graph-abc")
    commit_info = publisher.get_path_commit_info(target)
    assert commit_info and commit_info["commit"]
    assert commit_info["published_at_utc"]
    second = publisher.publish_graph_bundle(bundle, target, "graph-abc")
    assert second["status"] == "already_published"

    conflicting = make_bundle(tmp_path / "bundle-conflict", "graph-other", "different\n")
    with pytest.raises(PublicationError):
        publisher.publish_graph_bundle(conflicting, target, "graph-other")

    remote_file = subprocess.run(["git", "--git-dir", str(tmp_path / "remote.git"),
                                  "show", "main:" + target + "/COMPLETED.json"],
                                 check=True, stdout=subprocess.PIPE, text=True).stdout
    assert json.loads(remote_file)["graph_identity_sha256"] == "graph-abc"


def test_concurrent_graph_publications_rebase_without_losing_either_result(tmp_path):
    _, repo_a = make_remote(tmp_path)
    repo_b = tmp_path / "repo-b"
    subprocess.run(["git", "clone", str(tmp_path / "remote.git"), str(repo_b)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for repo in (repo_a, repo_b):
        git(repo, "config", "user.name", "Test")
        git(repo, "config", "user.email", "test@example.com")
    pub_a = GitHubPublisher(repo_a, branch="main", allow_non_github_remote=True, retries=8)
    pub_b = GitHubPublisher(repo_b, branch="main", allow_non_github_remote=True, retries=8)
    bundle_a = make_bundle(tmp_path / "bundle-a", "identity-a", "A\n")
    bundle_b = make_bundle(tmp_path / "bundle-b", "identity-b", "B\n")

    def publish(args):
        pub, bundle, target, identity = args
        return pub.publish_graph_bundle(bundle, target, identity)

    jobs = [
        (pub_a, bundle_a, "results/gset/experiment001/graphs/g001-G1", "identity-a"),
        (pub_b, bundle_b, "results/gset/experiment001/graphs/g007-G7", "identity-b"),
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, jobs))
    assert all(result["status"] == "published" for result in results)
    assert pub_a.is_graph_published(jobs[0][2], "identity-a")
    assert pub_b.is_graph_published(jobs[1][2], "identity-b")


def test_artifact_manifest_detects_tampering(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", "identity", "original\n")
    (bundle / "trace.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(PublicationError):
        verify_artifact_manifest(bundle, json.loads((bundle / "COMPLETED.json").read_text()))


def test_publisher_rejects_git_lfs_attributes(tmp_path):
    _, repo = make_remote(tmp_path)
    (repo / ".gitattributes").write_text("results/** filter=lfs\n", encoding="utf-8")
    git(repo, "add", ".gitattributes")
    git(repo, "commit", "-m", "configure lfs")
    git(repo, "push", "origin", "main")
    publisher = GitHubPublisher(repo, branch="main", allow_non_github_remote=True)
    with pytest.raises(PublicationError, match="Git LFS is configured"):
        publisher.ensure_campaign_manifest(
            "results/gset/experiment001/campaign.json",
            {"campaign_identity_sha256": "campaign-id"},
        )


def test_large_artifact_is_chunked_and_reassembled_without_lfs(tmp_path):
    from hyperplane_sweep.execution.publishing import chunk_large_files, restore_chunked_files
    root = tmp_path / "bundle"
    root.mkdir()
    original = bytes(range(256)) * 3
    target = root / "trajectory.npz"
    target.write_bytes(original)
    manifests = chunk_large_files(root, max_blob_bytes=32, chunk_bytes=17)
    assert len(manifests) == 1
    assert not target.exists()
    assert all((root / item["path"]).stat().st_size <= 32 for item in manifests[0]["chunks"])
    restored = restore_chunked_files(root)
    assert len(restored) == 1
    assert target.read_bytes() == original


def test_chunked_graph_bundle_survives_git_publication_and_fetch(tmp_path):
    from hyperplane_sweep.execution.publishing import chunk_large_files
    _, repo = make_remote(tmp_path)
    publisher = GitHubPublisher(repo, branch="main", allow_non_github_remote=True)
    bundle = tmp_path / "chunked-bundle"
    bundle.mkdir()
    payload = bytes(range(251)) * 10
    (bundle / "large-trace.bin").write_bytes(payload)
    chunk_large_files(bundle, max_blob_bytes=100, chunk_bytes=64)
    entries = []
    for path in sorted(bundle.rglob("*")):
        if path.is_file():
            entries.append({"path": path.relative_to(bundle).as_posix(),
                            "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {"schema_version": 1, "algorithm": "SHA-256", "artifact_count": len(entries),
                "total_size_bytes": sum(x["size_bytes"] for x in entries), "artifacts": entries}
    atomic_json(bundle / "artifact_manifest.json", manifest)
    completion = {"status": "complete", "graph_identity_sha256": "chunked-identity",
                  "verification_status": "passed",
                  "artifact_manifest_sha256": sha256(bundle / "artifact_manifest.json")}
    atomic_json(bundle / "COMPLETED.json", completion)
    target = "results/gset/experiment001/graphs/g002-G2"
    publisher.publish_graph_bundle(bundle, target, "chunked-identity")
    fetched, _ = publisher.fetch_graph_bundle(target, tmp_path / "fetched")
    assert (fetched / "large-trace.bin").read_bytes() == payload


def test_artifact_manifest_rejects_unmanifested_extra_files(tmp_path):
    bundle = make_bundle(tmp_path / "bundle", "identity-extra", "trace\n")
    (bundle / "untracked-extra.bin").write_bytes(b"not in the manifest")
    with pytest.raises(PublicationError, match="unmanifested files"):
        verify_artifact_manifest(bundle, json.loads((bundle / "COMPLETED.json").read_text()))


def test_publisher_rejects_git_lfs_pointer_content(tmp_path):
    _, repo = make_remote(tmp_path)
    publisher = GitHubPublisher(repo, branch="main", allow_non_github_remote=True)
    bundle = tmp_path / "lfs-pointer-bundle"
    bundle.mkdir()
    (bundle / "pointer.bin").write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "a" * 64 + "\nsize 100\n", encoding="ascii")
    with pytest.raises(PublicationError, match="Git LFS pointer files are forbidden"):
        publisher._check_local_blob_sizes(bundle)


def test_graph_revision_keeps_parent_and_rejects_stale_overwrite(tmp_path):
    from hyperplane_sweep.execution.publishing import gset_integration_paths
    _, repo = make_remote(tmp_path)
    publisher = GitHubPublisher(repo, branch="main", allow_non_github_remote=True)
    receipt, target = gset_integration_paths("gset", "experiment005", "G1")
    old_campaign = {"campaign_identity_sha256": "old-campaign"}
    publisher.ensure_campaign_manifest(receipt, old_campaign)
    original = make_bundle(tmp_path / "original", "old-graph", "original trajectory\n")
    old_marker = json.loads((original / "COMPLETED.json").read_text())
    old_marker.update({"campaign_id": "experiment005", "campaign_identity_sha256": "old-campaign",
                       "benchmark": "gset", "graph_name": "G1", "factor_sha256": "same-factor"})
    atomic_json(original / "COMPLETED.json", old_marker)
    publisher.publish_graph_bundle(original, target, "old-graph")
    ref = publisher._fetch_ref("main")
    parent = git(repo, "rev-parse", ref)
    tree = git(repo, "rev-parse", f"{parent}:{target}")
    blob = git(repo, "rev-parse", f"{parent}:{receipt}")
    revised = make_bundle(tmp_path / "revision", "new-graph", "original trajectory\nextension\n")
    marker = json.loads((revised / "COMPLETED.json").read_text())
    marker.update({**{k: v for k, v in old_marker.items()
                      if k not in ("graph_identity_sha256", "artifact_manifest_sha256",
                                   "campaign_id", "campaign_identity_sha256")},
                   "campaign_id": "experiment006", "campaign_identity_sha256": "new-campaign"})
    atomic_json(revised / "COMPLETED.json", marker)
    campaign = {"campaign_identity_sha256": "new-campaign",
                "extension": {"parent_commit": parent,
                              "parent_graph_identity_sha256": "old-graph",
                              "parent_campaign_identity_sha256": "old-campaign"}}
    # An unrelated commit after parent capture must survive the revision.
    git(repo, "checkout", "--detach", ref)
    (repo / "unrelated.txt").write_text("keep me\n", encoding="utf-8")
    git(repo, "add", "unrelated.txt")
    git(repo, "commit", "-m", "unrelated result")
    git(repo, "push", "origin", "HEAD:main")
    result = publisher.revise_graph_bundle(revised, target, receipt, campaign,
                    parent_commit=parent, parent_tree=tree, parent_receipt_blob=blob)
    assert result["status"] == "published"
    current = publisher._fetch_ref("main")
    assert git(repo, "show", f"{current}:unrelated.txt") == "keep me"
    assert git(repo, "show", f"{parent}:{target}/trace.txt") == "original trajectory"
    assert git(repo, "show", f"{current}:{target}/trace.txt") == "original trajectory\nextension"
    with pytest.raises(PublicationError, match="stale overwrite"):
        publisher.revise_graph_bundle(revised, target, receipt, campaign,
                    parent_commit=parent, parent_tree=tree, parent_receipt_blob=blob)
