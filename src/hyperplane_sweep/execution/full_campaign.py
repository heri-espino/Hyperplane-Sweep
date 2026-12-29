"""One shared, exact-runtime-locked 86-graph campaign across ten Windows VMs.

Keep the graph as the scheduling and publication unit. Each VM executes its
assigned list serially, preserving the per-graph checkpoint/receipt identity.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback

from numba import set_num_threads

from ..benchmarks.identity import source_fingerprint
from ..benchmarks.persistence import atomic_json, sha256
from ..benchmarks.registry import ROOT, resolve_graphs
from ..eva.backend_selection import require_physical_cuda
from ..provenance import collect_environment, collect_hardware
from .campaign import (_protocol_document, _stable_environment_fingerprint,
                       _stable_hardware_fingerprint, _validate_cpu_workers)
from .continuation import extend_gset_graph, LEGACY_SOURCE
from .preflight import _expose_standard_nvidia_smi_path
from .publishing import GitHubPublisher, PublicationError, gset_integration_paths
from .remote_verification import verify_published_graph
from .worker import _campaign_document, _git_source_state, run_worker

CAMPAIGN_ID = "experiment007"
PROTOCOL_ID = "hyperplane-sweep-protocol-v10"
LABELS = ("02", "03", "08", "15", "18", "19", "20", "21", "22", "23")
REFERENCE = ROOT / "configs/hardware/full-campaign-reference.json"
ASSIGNMENTS = ROOT / "configs/hardware/full-campaign-assignments.json"


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _now():
    return datetime.now(timezone.utc).isoformat()


def reference_runtime():
    """Keep every stable field of the seven matching v8 runs except protocol bytes."""
    reference = _json(REFERENCE)
    environment = deepcopy(reference["environment"])
    environment["project_file_sha256"]["configs/protocol.yaml"] = sha256(ROOT / "configs/protocol.yaml")
    return {"hardware_fingerprint": reference["hardware_fingerprint"],
            "environment_fingerprint": _stable_environment_fingerprint(environment),
            "conda_explicit_lock_sha256": environment["conda_explicit_lock_sha256"]}


def validate_reference_runtime(document):
    expected = reference_runtime()
    for key, value in expected.items():
        if document.get(key) != value:
            raise ValueError(f"Reference runtime mismatch: {key}; expected {value}, got {document.get(key)}")
    return expected


def validated_assignments():
    plan = _json(ASSIGNMENTS)
    if (plan["campaign_id"], plan["protocol_id"], plan["seed_ids"], plan["master_seed"]) != (
            CAMPAIGN_ID, PROTOCOL_ID, list(range(31)), 2026):
        raise ValueError("Unexpected campaign plan")
    rows = plan["assignments"]
    if tuple(row["label"] for row in rows) != LABELS:
        raise ValueError("Runner mapping differs from the ten approved labels")
    for benchmark, count in (("gset", 71), ("snap_dimacs10", 15)):
        names = [name for row in rows for name in row[benchmark]]
        expected = {r.name for r in resolve_graphs(benchmark, "all")}
        if len(names) != count or len(set(names)) != count or set(names) != expected:
            raise ValueError(f"{benchmark}: missing or duplicate assignments")
    for i, row in enumerate(rows, 1):
        if row["gset"][0] != f"G{i}":
            raise ValueError("Previously assigned pilot graphs must remain on their original VMs")
    return rows


def preflight(label):
    if os.name != "nt" or os.environ.get("COMPUTERNAME", "").lower() != f"pcag103a-{label}":
        raise ValueError("Unexpected physical VM")
    if os.environ.get("RUNNER_NAME", "").lower() != f"pcag103a-{label}--hyperplane-sweep":
        raise ValueError("Unexpected Actions runner")
    source = _git_source_state(ROOT)
    if (not source["commit"] or source["commit"] != os.environ.get("HYPERPLANE_SWEEP_SOURCE_SHA")
            or source["working_tree_clean"] is not True):
        raise ValueError("The pinned source checkout must be clean")
    protocol, _ = _protocol_document()
    if protocol["protocol_id"] != PROTOCOL_ID:
        raise ValueError("Incorrect full-campaign protocol")
    _validate_cpu_workers(32)
    set_num_threads(32)
    _expose_standard_nvidia_smi_path()
    require_physical_cuda()
    hardware = collect_hardware()
    environment = collect_environment(ROOT, source_fingerprint())
    if hardware.get("clock", {}).get("ntp_sync_status") != "synchronized":
        raise ValueError("Windows clock synchronization is not confirmed")
    actual = {"hardware_fingerprint": _stable_hardware_fingerprint(hardware),
              "environment_fingerprint": _stable_environment_fingerprint(environment),
              "conda_explicit_lock_sha256": environment.get("conda_explicit_lock_sha256")}
    validate_reference_runtime(actual)
    return {"status": "passed", "label": label, "source_commit": source["commit"],
            **actual, "hardware": hardware, "environment": environment}


def worker_arguments(benchmark, graph, label, local_root):
    # Reuse the normal worker parser, including all its default checkpoint
    # and monitoring parameters. Each graph has its own stable worker id.
    from ..benchmarks.cli import _worker_parser
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    _worker_parser(sub)
    return parser.parse_args(["worker", "--gset-integration", "--benchmark", benchmark,
        "--graphs", graph, "--campaign-id", CAMPAIGN_ID,
        "--worker-id", f"PCAG103A-{label}-{graph}", "--worker-index", "0",
        "--worker-count", "8", "--max-graphs", "1", "--seeds", "31",
        "--master-seed", "2026", "--threads", "32", "--branch", "main",
        "--base-branch", "main", "--local-root", str(local_root)])


def verify_arguments(benchmark, graph, verification_root):
    return argparse.Namespace(benchmark=benchmark, graph=graph, campaign_id=CAMPAIGN_ID,
        gset_integration=True, remote="origin", branch="main", base_branch="main",
        local_root=Path(verification_root), output=None, recompute_eva=True,
        replay=True, replay_seeds=None)


def supersede_unfinished_v8(publisher, receipt_path, target, document):
    """Replace only an abandoned v8 manifest, never a completed graph.

    The original graph owner runs the same runner label serially; the old
    receipt is retained in Git history. Compare exact objects on every retry.
    """
    ref = publisher._fetch_ref(publisher.branch)
    base = publisher._git("rev-parse", ref).stdout.decode().strip()
    old = publisher.get_remote_json(receipt_path, ref=base)
    if old is None or old.get("campaign_identity_sha256") == document["campaign_identity_sha256"]:
        return
    if (old.get("campaign_id") != "experiment005" or old.get("source_commit_sha") != LEGACY_SOURCE
            or old.get("protocol_id") != "hyperplane-sweep-protocol-v8"):
        raise PublicationError("Not an approved unfinished v8 manifest")
    if publisher._git("cat-file", "-e", f"{base}:{target}", check=False).returncode == 0:
        raise PublicationError("Graph already exists; use verified continuation instead")
    old_blob = publisher._git("rev-parse", f"{base}:{receipt_path}").stdout.decode().strip()
    for _ in range(publisher.retries):
        ref = publisher._fetch_ref(publisher.branch)
        base = publisher._git("rev-parse", ref).stdout.decode().strip()
        current = publisher.get_remote_json(receipt_path, ref=base)
        if current and current.get("campaign_identity_sha256") == document["campaign_identity_sha256"]:
            return
        if (publisher._git("rev-parse", f"{base}:{receipt_path}").stdout.decode().strip() != old_blob
                or publisher._git("cat-file", "-e", f"{base}:{target}", check=False).returncode == 0):
            raise PublicationError("Unfinished graph changed concurrently")
        worktree = Path(tempfile.mkdtemp(prefix="hs-receipt-update-"))
        worktree.rmdir()
        try:
            publisher._git("worktree", "add", "--detach", str(worktree), base)
            atomic_json(worktree / receipt_path, document)
            publisher._git("add", "--", receipt_path, cwd=worktree)
            publisher._git("commit", "--no-gpg-sign", "-m",
                f"experiment: supersede incomplete v8 receipt for {Path(target).name}", cwd=worktree)
            pushed = publisher._git("push", publisher.remote, f"HEAD:refs/heads/{publisher.branch}",
                                    cwd=worktree, check=False)
            if pushed.returncode == 0:
                return
            if not any(term in pushed.stderr.decode(errors="replace").lower()
                       for term in ("non-fast-forward", "fetch first", "rejected")):
                raise PublicationError("Could not update the incomplete graph receipt")
        finally:
            publisher._git("worktree", "remove", "--force", str(worktree), check=False)
            publisher._git("worktree", "prune", check=False)
    raise PublicationError("Unfinished receipt update retries exhausted")


def run_graph_task(benchmark, graph, label, local_root, verification_root):
    receipt_path, target = gset_integration_paths(benchmark, CAMPAIGN_ID, graph)
    publisher = GitHubPublisher(ROOT)
    marker = publisher.get_graph_completion(target)
    if benchmark == "snap_dimacs10":
        # A single graph is materialized before its manifest is frozen. The
        # persistent cache is outside the worktree via an ignored junction.
        subprocess.run([sys.executable, str(ROOT / "scripts/fetch_snap.py"), "--graphs", graph],
                       cwd=ROOT, check=True)
    if marker is not None:
        old = publisher.get_remote_json(receipt_path)
        if not old:
            raise PublicationError("Published graph is missing its provenance receipt")
        if benchmark == "gset" and old.get("protocol_id") == "hyperplane-sweep-protocol-v8":
            # One-time recovery of the missing terminal states and completion
            # of GW, retaining all measured v8 trajectory prefixes.
            result = extend_gset_graph(argparse.Namespace(
                graph=graph, max_iterations=1000, patience=100, reconstruct_legacy=True,
                factor_file=None, local_root=Path(local_root), remote="origin",
                branch="main", dry_run=False))
        elif (marker.get("campaign_id") == CAMPAIGN_ID
              and old.get("source_commit_sha") == os.environ["HYPERPLANE_SWEEP_SOURCE_SHA"]):
            validate_reference_runtime(old)
            if (old.get("rounding_config", {}).get("max_rounds") != 1000
                    or old.get("rounding_config", {}).get("iteration_patience") != 100
                    or old.get("rounding_config", {}).get("gw_patience_enabled") is not False):
                raise PublicationError("Published graph has a different budget; refusing to downgrade")
            result = {"status": "already_published"}
        else:
            raise PublicationError("An unrelated completed graph occupies the target")
    else:
        args = worker_arguments(benchmark, graph, label, local_root)
        protocol, raw = _protocol_document()
        records = resolve_graphs(benchmark, graph)
        document, _ = _campaign_document(args, records, protocol, raw, list(range(31)))
        validate_reference_runtime(document)
        supersede_unfinished_v8(publisher, receipt_path, target, document)
        result = run_worker(args)
        if result["status"] != "complete":
            raise RuntimeError(f"Graph worker did not complete: {result['status']}")
    verification = verify_published_graph(verify_arguments(benchmark, graph, verification_root))
    if verification["status"] != "passed":
        raise RuntimeError(f"Independent replay failed: {verification.get('errors')}")
    return {"result": result, "verification": verification}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, choices=LABELS)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--verification-root", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    row = next(r for r in validated_assignments() if r["label"] == args.label)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    receipt = preflight(args.label)
    atomic_json(args.evidence_dir / "preflight.json", receipt)
    print(f"VM {args.label} matches the frozen hardware/software reference.", flush=True)
    if args.preflight_only:
        return 0
    tasks = [(benchmark, graph) for benchmark in ("gset", "snap_dimacs10")
             for graph in row[benchmark]]
    summary = {"label": args.label, "campaign_id": CAMPAIGN_ID, "source_commit": receipt["source_commit"],
               "started_at_utc": _now(), "tasks": []}
    output = args.evidence_dir / "graph-status.json"
    for benchmark, graph in tasks:
        entry = {"benchmark": benchmark, "graph": graph, "started_at_utc": _now()}
        print(f"Starting {benchmark}/{graph}", flush=True)
        try:
            preflight(args.label)
            task = run_graph_task(benchmark, graph, args.label, args.local_root,
                                  args.verification_root)
            # Full remote verification is saved once per graph as runner evidence.
            atomic_json(args.evidence_dir / f"{benchmark}-{graph}-verification.json",
                        task["verification"])
            entry.update(status="passed", result=task["result"].get("status"))
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                         traceback=traceback.format_exc())
            print(entry["traceback"], file=sys.stderr, flush=True)
        entry["finished_at_utc"] = _now()
        summary["tasks"].append(entry)
        atomic_json(output, summary)
    summary["finished_at_utc"] = _now()
    atomic_json(output, summary)
    return 0 if all(item["status"] == "passed" for item in summary["tasks"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
