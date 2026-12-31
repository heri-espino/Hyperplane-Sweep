"""Disposable multi-VM workers with graph-atomic GitHub publication."""
from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from ..benchmarks.registry import ROOT, resolve_graphs
from ..benchmarks.persistence import atomic_json, sha256
from ..benchmarks.identity import source_fingerprint
from ..rounding import METHODS
from ..provenance import collect_hardware, collect_environment
from numba import set_num_threads
from ..eva.backend_selection import require_physical_cuda
from .campaign import (
    run_campaign, CampaignLock, _build_configs, _protocol_document,
    _validate_cpu_workers, _stable_hardware_fingerprint,
    _stable_environment_fingerprint, ROOT as CAMPAIGN_ROOT,
)
from .publishing import (
    GitHubPublisher, assign_static_shard, graph_result_path, graph_slug,
    build_graph_bundle, make_graph_identity, gset_integration_paths,
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _stable_record(record):
    value = record.to_dict()
    value.pop("path", None)
    # These fields are learned from a worker-local download manifest. The
    # immutable registry checksum and per-graph raw/canonical hashes are
    # recorded separately after loading the graph.
    value.pop("raw_sha256", None)
    metadata = dict(value.get("metadata") or {})
    # Archive checksums come from each worker's local download manifest. A VM
    # only imports its assigned shard, so these values are not cohort-wide and
    # must not enter the shared campaign identity. Preserve them in the
    # per-graph acquisition receipts and graph provenance instead.
    metadata.pop("archive_sha256", None)
    metadata.pop("canonical_graph_sha256", None)
    value["metadata"] = metadata
    return value


def _seed_ids(args, protocol):
    maximum = int(protocol["seed_policy"]["default_seed_count"])
    explicit = getattr(args, "seed_ids", None)
    if explicit:
        ids = [int(x.strip()) for x in explicit.split(",") if x.strip()] if isinstance(explicit, str) else [int(x) for x in explicit]
    else:
        count = int(args.seeds)
        if not 1 <= count <= maximum:
            raise ValueError(f"seeds must be in 1..{maximum}")
        ids = list(range(count))
    if not ids or len(ids) != len(set(ids)) or any(x < 0 or x >= maximum for x in ids):
        raise ValueError(f"seed IDs must be unique values in 0..{maximum - 1}")
    return ids


def _registry_identity(benchmark):
    if benchmark == "biqmac":
        path = ROOT / "data/cache/biqmac/manifest.json"
    else:
        path = ROOT / "configs/datasets" / f"{benchmark}.csv"
    if not path.is_file():
        return {"path": path.relative_to(ROOT).as_posix(), "sha256": None}
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}


def _git_source_state(repository_root):
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(repository_root), *args],
                                           text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        except Exception:
            return None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain") if commit else None
    return {"commit": commit, "branch": git("branch", "--show-current") if commit else None,
            "working_tree_clean": (status == "") if status is not None else None}


def _git_remote_identity(repository_root, remote_name):
    try:
        url = subprocess.check_output(["git", "-C", str(repository_root), "remote", "get-url", remote_name],
                                      text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except Exception:
        return None
    if "://" in url:
        from urllib.parse import urlsplit
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        path = parsed.path.strip("/")
        return f"{host}/{path}".removesuffix(".git")
    if "@" in url and ":" in url:
        host, path = url.split("@", 1)[1].split(":", 1)
        return f"{host.lower()}/{path.strip('/')}".removesuffix(".git")
    return url.rstrip("/").removesuffix(".git")


def _campaign_document(args, records, protocol, protocol_raw, seed_ids, *, capture_runtime=True):
    eva_config, rounding_config = _build_configs(args.benchmark, args, protocol)
    source_sha = source_fingerprint()
    git_state = _git_source_state(ROOT)
    registry = _registry_identity(args.benchmark)
    hardware_fingerprint = None
    environment_fingerprint = None
    conda_explicit_lock_sha256 = None
    if capture_runtime:
        set_num_threads(int(args.threads))
        hardware = collect_hardware()
        environment = collect_environment(CAMPAIGN_ROOT, source_sha)
        if sys.platform == "win32" and not environment.get("conda_explicit_lock_sha256"):
            raise RuntimeError(
                "Windows production workers require an explicit Conda package lock from the existing user-owned environment."
            )
        hardware_fingerprint = _stable_hardware_fingerprint(hardware)
        environment_fingerprint = _stable_environment_fingerprint(environment)
        conda_explicit_lock_sha256 = environment.get("conda_explicit_lock_sha256")
    payload = {
        "schema_version": 1,
        "campaign_id": args.campaign_id,
        "benchmark": args.benchmark,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": hashlib.sha256(protocol_raw).hexdigest(),
        "source_fingerprint_sha256": source_sha,
        "source_commit_sha": git_state["commit"],
        "source_working_tree_clean": git_state["working_tree_clean"],
        "hardware_fingerprint": hardware_fingerprint,
        "environment_fingerprint": environment_fingerprint,
        "conda_explicit_lock_sha256": conda_explicit_lock_sha256,
        "dataset_registry": registry,
        "selected_graphs": [_stable_record(record) for record in records],
        "seed_ids": seed_ids,
        "master_seed": int(args.master_seed),
        "methods": list(METHODS),
        "eva_config_requested": asdict(eva_config),
        "rounding_config": asdict(rounding_config),
        "rank_policy": {
            "gset": "min(n, ceil(sqrt(2*(n+1))))",
            "biqmac": "min(n, ceil(sqrt(2*(n+1))))",
            "snap_dimacs10": 100,
        },
        "backend_policy": {
            "requested": "cuda",
            "selected_backend_required": "cuda",
            "physical_nvidia_gpu_required": True,
            "cpu_fallback": "forbidden",
            "cuda_simulator": "forbidden_in_production",
            "cpu_role": "parallel rounding, graph loading, objective/score auditing and independent verification",
        },
        "storage_policy": "Completed G-Set factor and terminal state retained in graph bundle; active checkpoints and non-G-Set factors remain worker-local",
        "worker_count": int(args.worker_count),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    identity = hashlib.sha256(canonical).hexdigest()
    return {**payload, "campaign_identity_sha256": identity,
            "created_at_utc": _utc_now()}, identity


def _local_graph_dir(worker_root: Path, record) -> Path:
    return worker_root / "graphs" / graph_slug(record.graph_id, record.name)


def _graph_campaign_args(args, record, run_dir: Path, seed_ids, resume: bool):
    return SimpleNamespace(
        benchmark=args.benchmark,
        graphs=record.name,
        fetch_missing=bool(args.fetch_missing),
        seeds=len(seed_ids),
        seed_ids=seed_ids,
        master_seed=int(args.master_seed),
        threads=int(args.threads),
        backend="cuda",
        storage=args.storage,
        output_base=Path(args.local_root),
        run_dir=run_dir,
        resume=resume,
        eva_checkpoint_seconds=float(args.eva_checkpoint_seconds),
        rounding_checkpoint_rounds=int(args.rounding_checkpoint_rounds),
        rounding_checkpoint_seconds=float(args.rounding_checkpoint_seconds),
        rounding_max_seconds=args.rounding_max_seconds,
        patience_iterations=getattr(args, "patience_iterations", None),
        patience_seconds=getattr(args, "patience_seconds", None),
        biqmac_max_seconds=args.biqmac_max_seconds,
        monitor_interval_seconds=float(args.monitor_interval_seconds),
        require_cuda=True,
    )


def run_worker(args):
    """Run this worker's deterministic shard and publish each complete graph.

    `max_graphs` limits newly completed/published graphs in this invocation,
    not the number of assigned graphs. Re-running the same command skips
    graph bundles already committed remotely and resumes local checkpoints.
    """
    if not re.fullmatch(r"experiment\d{3,}", args.campaign_id):
        raise ValueError("campaign_id must be experiment001, experiment002, ...")
    _validate_cpu_workers(args.threads)
    if not args.dry_run:
        require_physical_cuda()
    worker_id = args.worker_id or platform.node()
    if worker_id in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", worker_id):
        raise ValueError("worker_id must be a safe path segment containing only letters, numbers, dot, underscore and hyphen")
    if args.max_graphs is not None and args.max_graphs < 1:
        raise ValueError("max_graphs must be positive")

    protocol, protocol_raw = _protocol_document()
    required_worker_count = int(protocol["execution"]["worker_count_default"])
    if int(args.worker_count) != required_worker_count:
        raise ValueError(
            f"This protocol requires exactly {required_worker_count} workers; "
            f"received {args.worker_count}. A different worker count requires a new protocol."
        )
    seed_ids = _seed_ids(args, protocol)
    if args.fetch_missing and args.benchmark == "biqmac" and not (ROOT / "data/cache/biqmac/manifest.json").exists():
        from .campaign import _fetch_benchmark
        _fetch_benchmark(args.benchmark, "all")
    records = resolve_graphs(args.benchmark, args.graphs)
    if getattr(args, "reassign_graphs", None):
        assigned = resolve_graphs(args.benchmark, args.reassign_graphs)
        allowed = {(r.graph_id, r.name) for r in records}
        if any((r.graph_id, r.name) not in allowed for r in assigned):
            raise ValueError("--reassign-graphs must be a subset of the campaign's --graphs selection")
    else:
        assigned = assign_static_shard(records, int(args.worker_index), int(args.worker_count))
    if not assigned:
        raise ValueError(f"Worker {args.worker_index}/{args.worker_count} has no graphs in the selected registry")

    campaign_doc, campaign_identity = _campaign_document(
        args, records, protocol, protocol_raw, seed_ids,
        capture_runtime=not bool(args.dry_run),
    )
    integration_target = None
    if getattr(args, "gset_integration", False):
        expected = {"experiment004": ("hyperplane-sweep-protocol-v7", [0]),
                    "experiment005": ("hyperplane-sweep-protocol-v8", list(range(31))),
                    "experiment006": ("hyperplane-sweep-protocol-v9", list(range(31))),
                    "experiment007": ("hyperplane-sweep-protocol-v10", list(range(31)))}
        expected_protocol, expected_seeds = expected.get(args.campaign_id, (None, None))
        if (len(records) != 1 or len(assigned) != 1 or seed_ids != expected_seeds
                or protocol["protocol_id"] != expected_protocol
                or args.worker_index != 0 or args.fetch_missing
                or int(args.master_seed) != 2026 or int(args.threads) != 32):
            raise ValueError("Descriptive G-Set trials require their frozen protocol, exact seeds, one bundled graph, index 0, master 2026 and 32 threads")
        receipt_path, integration_target = gset_integration_paths(args.benchmark, args.campaign_id, assigned[0].name)
        if args.campaign_id == "experiment007" and not args.dry_run:
            from .full_campaign import validate_reference_runtime
            validate_reference_runtime(campaign_doc)
        campaign_path = Path(receipt_path)
    else:
        campaign_path = Path("results") / args.benchmark / args.campaign_id / "campaign.json"
    if not args.dry_run:
        if not campaign_doc.get("source_commit_sha"):
            raise RuntimeError("Distributed publication requires a Git clone with a recorded source commit; do not run workers from an extracted ZIP")
        if campaign_doc.get("source_working_tree_clean") is not True:
            raise RuntimeError("Distributed publication requires a clean source working tree. Commit/tag the exact source and protocol before starting workers")
    if args.dry_run:
        return {
            "status": "dry_run", "campaign_id": args.campaign_id,
            "campaign_identity_sha256": campaign_identity,
            "source_commit_sha": campaign_doc.get("source_commit_sha"),
            "source_working_tree_clean": campaign_doc.get("source_working_tree_clean"),
            "worker_id": worker_id, "worker_index": args.worker_index,
            "worker_count": args.worker_count,
            "assigned_graphs": [r.name for r in assigned],
            "seed_ids": seed_ids, "methods": list(METHODS),
            "rounding_workers": int(args.threads),
            "required_eva_backend": "cuda", "cpu_fallback": False,
            "expected_trajectories_per_graph": len(seed_ids) * len(METHODS),
            "protocol_id": protocol["protocol_id"],
            "rounding_config": campaign_doc["rounding_config"],
            "publication_branch": args.branch,
        }

    publisher = GitHubPublisher(
        ROOT, remote=args.remote, branch=args.branch,
        base_branch=args.base_branch,
        allow_non_github_remote=bool(getattr(args, "allow_non_github_remote", False)),
    )
    publisher.ensure_campaign_manifest(campaign_path.as_posix(), campaign_doc)
    worker_root = Path(args.local_root) / args.benchmark / args.campaign_id / worker_id
    worker_root.mkdir(parents=True, exist_ok=True)
    state_path = worker_root / "worker_state.json"
    expected_worker_identity = {
        "campaign_identity_sha256": campaign_identity,
        "worker_id": worker_id,
        "worker_index": int(args.worker_index),
        "worker_count": int(args.worker_count),
        "assigned_graphs": [r.name for r in assigned],
    }
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for key, value in expected_worker_identity.items():
            if state.get(key) != value:
                raise ValueError(f"Local worker state mismatch for {key}; use a new worker directory or restore the original assignment")
    else:
        state = {**expected_worker_identity, "created_at_utc": _utc_now(),
                 "completed_graphs": [], "attempts": []}
        atomic_json(state_path, state)

    published_this_invocation = 0
    skipped_remote = []
    published = []
    with CampaignLock(worker_root):
        for record in assigned:
            target = integration_target or graph_result_path(args.benchmark, args.campaign_id, record.graph_id, record.name)
            remote_completion = publisher.get_graph_completion(target)
            if remote_completion is not None:
                if remote_completion.get("campaign_identity_sha256") != campaign_identity:
                    raise RuntimeError(f"Remote graph {record.name} belongs to a different campaign identity")
                if (remote_completion.get("graph_id") != record.graph_id
                        or remote_completion.get("graph_name") != record.name
                        or remote_completion.get("verification_status") != "passed"):
                    raise RuntimeError(f"Remote completion record for {record.name} is inconsistent")
                remote_graph_identity = remote_completion.get("graph_identity_sha256")
                publisher.verify_remote_graph(target, remote_graph_identity)
                skipped_remote.append(record.name)
                if record.name not in state["completed_graphs"]:
                    state["completed_graphs"].append(record.name)
                    atomic_json(state_path, state)
                continue

            if args.max_graphs is not None and published_this_invocation >= args.max_graphs:
                break

            local_run_dir = _local_graph_dir(worker_root, record)
            manifest_path = local_run_dir / "experiment_manifest.json"
            resume = manifest_path.is_file()
            if local_run_dir.exists() and not resume:
                orphan_root = worker_root / "orphaned-local-attempts"
                orphan_root.mkdir(parents=True, exist_ok=True)
                orphan = orphan_root / f"{local_run_dir.name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
                shutil.move(str(local_run_dir), str(orphan))

            attempt = {
                "graph": record.name, "started_at_utc": _utc_now(),
                "resume": resume, "worker_id": worker_id,
            }
            state["attempts"].append(attempt)
            atomic_json(state_path, state)
            graph_args = _graph_campaign_args(args, record, local_run_dir, seed_ids, resume)
            graph_args.expected_hardware_fingerprint = campaign_doc.get("hardware_fingerprint")
            graph_args.expected_environment_fingerprint = campaign_doc.get("environment_fingerprint")
            result = run_campaign(graph_args)
            if result.get("status") != "complete" or result.get("verification") != "passed":
                attempt.update({"finished_at_utc": _utc_now(), "status": "failed", "result": result})
                atomic_json(state_path, state)
                raise RuntimeError(f"Graph {record.name} did not complete independent verification: {result}")

            local_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            graph_item = local_manifest["graphs"][0]
            graph_root = local_run_dir / graph_item["directory"]
            graph_meta = json.loads((graph_root / "graph.json").read_text(encoding="utf-8"))
            graph_identity_doc = json.loads((graph_root / "identity.json").read_text(encoding="utf-8"))
            graph_identity = make_graph_identity(
                campaign_identity, args.benchmark, record.graph_id, record.name,
                graph_meta.get("raw_graph_sha256"), graph_meta["canonical_graph_sha256"],
                hashlib.sha256(protocol_raw).hexdigest(), seed_ids,
                int(args.master_seed), list(METHODS),
            )
            verification = json.loads((local_run_dir / "verification.json").read_text(encoding="utf-8"))
            staging = worker_root / "publish-staging" / graph_slug(record.graph_id, record.name)
            prior_graph_attempts = [a.get("started_at_utc") for a in state["attempts"]
                                     if a.get("graph") == record.name and a.get("started_at_utc")]
            first_worker_attempt = min(prior_graph_attempts) if prior_graph_attempts else attempt["started_at_utc"]
            build_graph_bundle(
                local_run_dir, graph_item["directory"], staging,
                campaign_id=args.campaign_id, worker_id=worker_id,
                worker_index=args.worker_index, worker_count=args.worker_count,
                verification=verification, campaign_identity_sha256=campaign_identity,
                graph_identity_sha256=graph_identity,
                worker_attempt_started_at_utc=first_worker_attempt,
            )
            publication = publisher.publish_graph_bundle(staging, target, graph_identity)
            atomic_json(local_run_dir / "publication.json", {
                **publication, "published_at_utc": _utc_now(),
                "graph_identity_sha256": graph_identity,
                "campaign_identity_sha256": campaign_identity,
            })
            attempt.update({"finished_at_utc": _utc_now(), "status": "published",
                            "publication": publication})
            if record.name not in state["completed_graphs"]:
                state["completed_graphs"].append(record.name)
            atomic_json(state_path, state)
            published.append({"graph": record.name, **publication})
            if publication.get("status") == "published":
                published_this_invocation += 1

    return {
        "status": "complete" if len(skipped_remote) + len(published) == len(assigned) else "partial",
        "campaign_id": args.campaign_id,
        "campaign_identity_sha256": campaign_identity,
        "worker_id": worker_id,
        "worker_index": int(args.worker_index), "worker_count": int(args.worker_count),
        "assigned_graphs": [r.name for r in assigned],
        "skipped_already_published": skipped_remote,
        "published_this_invocation": published,
        "local_worker_state": str(state_path),
        "publication_branch": args.branch,
    }


def remote_campaign_status(args):
    """List graph completion markers committed to the shared Git branch."""
    records = resolve_graphs(args.benchmark, args.graphs)
    publisher = GitHubPublisher(ROOT, remote=args.remote, branch=args.branch,
                                base_branch=args.base_branch,
                                allow_non_github_remote=bool(getattr(args, "allow_non_github_remote", False)))
    rows = []
    ref = publisher._fetch_ref(args.branch) if publisher._remote_ref(args.branch) else None
    campaign_path = (Path("results") / args.benchmark / args.campaign_id / "campaign.json").as_posix()
    campaign_doc = publisher.get_remote_json(campaign_path, ref=ref) if ref else None
    for record in records:
        target = graph_result_path(args.benchmark, args.campaign_id, record.graph_id, record.name)
        marker = publisher.get_graph_completion(target, ref=ref) if ref else None
        commit_info = publisher.get_path_commit_info(target, ref=ref) if marker else None
        rows.append({"graph": record.name,
                     "status": "complete" if marker else "pending",
                     "verification": marker.get("verification_status") if marker else None,
                     "completed_at_utc": marker.get("completed_at_utc") if marker else None,
                     "clock_sync_status_at_start": marker.get("clock_sync_status_at_start") if marker else None,
                     "clock_sync_status_at_finish": marker.get("clock_sync_status_at_finish") if marker else None,
                     "published_commit": commit_info.get("commit") if commit_info else None,
                     "published_at_utc": commit_info.get("published_at_utc") if commit_info else None,
                     "published_size_bytes": marker.get("total_size_bytes") if marker else None,
                     "graph_identity_sha256": marker.get("graph_identity_sha256") if marker else None})
    completed = sum(row["status"] == "complete" for row in rows)
    total_bytes = sum(int(row["published_size_bytes"] or 0) for row in rows)
    return {"campaign_id": args.campaign_id, "benchmark": args.benchmark,
            "branch": args.branch, "graphs": rows,
            "campaign_identity_sha256": campaign_doc.get("campaign_identity_sha256") if campaign_doc else None,
            "source_commit_sha": campaign_doc.get("source_commit_sha") if campaign_doc else None,
            "publication_repository": campaign_doc.get("publication_repository") if campaign_doc else None,
            "protocol_sha256": campaign_doc.get("protocol_sha256") if campaign_doc else None,
            "completed": completed, "expected": len(rows),
            "coverage_fraction": completed / len(rows) if rows else 0.0,
            "total_graph_bundle_bytes": total_bytes,
            "average_graph_bundle_bytes": total_bytes / completed if completed else 0,
            "storage_note": "sum of current completed graph bundles in this campaign; excludes Git pack/history overhead and other campaigns"}
