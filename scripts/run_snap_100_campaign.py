"""Run the frozen SNAP experiment008 cohort on one assigned Windows VM.

The protocol is v11 (100 rounding iterations, patience 100). EVA settings and
the six rounding implementations are unchanged from the pinned v10 source.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
import traceback
from types import SimpleNamespace

from hyperplane_sweep.benchmarks.persistence import atomic_json, atomic_replace, atomic_text, sha256
from hyperplane_sweep.benchmarks.registry import ROOT, resolve_graphs
from hyperplane_sweep.benchmarks.cli import _worker_parser
import hyperplane_sweep.execution.full_campaign as full_campaign
from hyperplane_sweep.execution.remote_verification import verify_published_graph
from hyperplane_sweep.execution.worker import assign_static_shard, run_worker


SOURCE = Path(os.environ["SNAP_ARCHIVE_ROOT"])
CACHE = ROOT / "data/cache/snap_dimacs10"
EVIDENCE = Path(os.environ["SNAP_LOCAL_EVIDENCE"])
LABEL = os.environ["TARGET_LABEL"]
WORKER_INDEX = int(os.environ["WORKER_INDEX"])
WORKER_COUNT = int(os.environ["WORKER_COUNT"])
CAMPAIGN_ID = "experiment008"
LOCAL_ROOT = Path(os.environ["HYPERPLANE_SWEEP_LOCAL_ROOT"])
VERIFICATION_ROOT = Path(os.environ["HYPERPLANE_SWEEP_VERIFICATION_ROOT"])
PROTOCOL_ID = "hyperplane-sweep-protocol-v11"


def streamed_copy(src: Path, dst: Path) -> str:
    """Copy exact source bytes and flush before atomic replacement."""
    fd, tmp = tempfile.mkstemp(prefix=dst.name + "-", suffix=".part", dir=dst.parent)
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out:
            with src.open("rb") as inp:
                for block in iter(lambda: inp.read(1024 * 1024), b""):
                    digest.update(block)
                    out.write(block)
            out.flush()
            os.fsync(out.fileno())
        value = digest.hexdigest()
        if dst.exists():
            if sha256(dst) != value:
                raise ValueError("Existing cache archive differs from supplied source: " + dst.name)
        else:
            atomic_replace(tmp, dst)
        return value
    finally:
        Path(tmp).unlink(missing_ok=True)


def materialize(row: dict) -> dict:
    """Import one owner-provided archive without changing its OneDrive source."""
    name, matrix = row["name"], row["matrix"]
    candidates = [SOURCE / (matrix + suffix) for suffix in (".tar", ".tar.gz", ".tgz")]
    existing = [p for p in candidates if p.is_file()]
    if len(existing) != 1:
        raise ValueError(f"{matrix}: expected one original archive, found {[p.name for p in existing]}")
    original = existing[0]
    with original.open("rb") as f:
        gzip = f.read(2) == bytes((31, 139))
    archive = CACHE / (name + (".tar.gz" if gzip else ".tar"))
    CACHE.mkdir(parents=True, exist_ok=True)
    archive_sha = streamed_copy(original, archive)
    other = CACHE / (name + (".tar" if gzip else ".tar.gz"))
    if other.exists() and sha256(other) != archive_sha:
        raise ValueError(f"{name}: conflicting prior archive in persistent cache")
    manifest = CACHE / "download_manifest.json"
    prior = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"graphs": {}}
    frozen = prior["graphs"].get(name, {})
    if frozen.get("archive_sha256") and frozen["archive_sha256"] != archive_sha:
        raise ValueError(f"{name}: original archive differs from frozen manifest")
    target = CACHE / (name + ".mtx")
    with tarfile.open(archive, "r:*") as tf:
        matches = [m for m in tf.getmembers() if m.isfile() and PurePosixPath(m.name).name == matrix + ".mtx"]
        if len(matches) != 1:
            raise ValueError(f"{name}: expected exactly one {matrix}.mtx member")
        member = matches[0]
        fd, tmp = tempfile.mkstemp(prefix=name + "-", suffix=".mtx.part", dir=CACHE)
        try:
            digest = hashlib.sha256()
            with os.fdopen(fd, "wb") as out:
                stream = tf.extractfile(member)
                if stream is None:
                    raise ValueError("Cannot read expected matrix member")
                with stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                        out.write(block)
                out.flush()
                os.fsync(out.fileno())
            raw_sha = digest.hexdigest()
            if frozen.get("raw_sha256") and frozen["raw_sha256"] != raw_sha:
                raise ValueError(f"{name}: extracted matrix differs from frozen manifest")
            if target.exists():
                if sha256(target) != raw_sha:
                    raise ValueError(f"{name}: existing extracted matrix differs from source")
            else:
                atomic_replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)
    url = f"https://sparse.tamu.edu/MM/{row['collection']}/{matrix}.tar.gz"
    atomic_text(CACHE / (name + ".archive.sha256"), archive_sha + "  " + url + "\n")
    receipt = {
        "graph": name,
        "archive_filename": original.name,
        "archive_sha256": archive_sha,
        "archive_bytes": archive.stat().st_size,
        "compression": "gzip" if gzip else "tar",
        "matrix_member": member.name,
        "raw_sha256": raw_sha,
        "source_url": url,
        "acquisition": "owner-provided OneDrive archive",
    }
    atomic_json(EVIDENCE / (name + "-acquisition.json"), receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


def worker_arguments(graph: str, dry_run: bool = False):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    _worker_parser(sub)
    argv = [
        "worker",
        "--benchmark", "snap_dimacs10",
        "--graphs", "all",
        "--campaign-id", CAMPAIGN_ID,
        "--worker-id", f"PCAG103A-{LABEL}-{graph}",
        "--worker-index", str(WORKER_INDEX),
        "--worker-count", str(WORKER_COUNT),
        "--reassign-graphs", graph,
        "--seeds", "31",
        "--master-seed", "2026",
        "--threads", "32",
        "--branch", "main",
        "--base-branch", "main",
        "--local-root", str(LOCAL_ROOT),
    ]
    if dry_run:
        argv.append("--dry-run")
    return parser.parse_args(argv)


def verify_arguments(graph: str):
    return SimpleNamespace(
        benchmark="snap_dimacs10",
        graph=graph,
        campaign_id=CAMPAIGN_ID,
        remote="origin",
        branch="main",
        base_branch="main",
        local_root=VERIFICATION_ROOT,
        output=None,
        recompute_eva=True,
        replay=True,
        replay_seeds=None,
    )


def main() -> int:
    if WORKER_COUNT != 10:
        raise ValueError("experiment008 requires the ten-worker v11 assignment.")
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Owner-provided SNAP archive folder is missing: {SOURCE}")
    if not EVIDENCE.is_dir():
        raise FileNotFoundError(f"Workflow evidence folder is missing: {EVIDENCE}")

    # Reuse the strict v10 hardware/software admission logic, with only the
    # expected protocol identifier advanced to v11. The protocol file hash is
    # updated by reference_runtime(); no package or hardware lock is relaxed.
    full_campaign.PROTOCOL_ID = PROTOCOL_ID
    records = resolve_graphs("snap_dimacs10", "all")
    if len(records) != 15:
        raise ValueError(f"Expected 15 SNAP/DIMACS10 graphs, found {len(records)}.")
    assigned = assign_static_shard(records, WORKER_INDEX, WORKER_COUNT)
    if not assigned:
        raise ValueError(f"Worker {WORKER_INDEX}/{WORKER_COUNT} has no assigned SNAP graphs.")

    atomic_json(EVIDENCE / "preflight.json", full_campaign.preflight(LABEL))
    with (ROOT / "configs/datasets/snap_dimacs10.csv").open(newline="", encoding="utf-8") as f:
        registry = {row["name"]: row for row in csv.DictReader(f)}
    summary = {
        "campaign_id": CAMPAIGN_ID,
        "protocol_id": PROTOCOL_ID,
        "label": LABEL,
        "worker_index": WORKER_INDEX,
        "worker_count": WORKER_COUNT,
        "source_commit": os.environ["HYPERPLANE_SWEEP_SOURCE_SHA"],
        "assigned_graphs": [r.name for r in assigned],
        "graphs": [],
    }

    for record in assigned:
        graph = record.name
        entry = {"graph": graph}
        print("Starting experiment008 SNAP " + graph, flush=True)
        try:
            full_campaign.preflight(LABEL)
            acquired = materialize(registry[graph])
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/fetch_snap.py"), "--graphs", graph],
                cwd=ROOT,
                check=True,
            )
            dry = run_worker(worker_arguments(graph, dry_run=True))
            config = dry.get("rounding_config", {})
            if (
                dry.get("protocol_id") != PROTOCOL_ID
                or dry.get("assigned_graphs") != [graph]
                or dry.get("seed_ids") != list(range(31))
                or dry.get("worker_count") != 10
                or config.get("max_rounds") != 100
                or config.get("iteration_patience") != 100
                or config.get("gw_patience_enabled") is not False
                or config.get("workers") != 32
            ):
                raise RuntimeError("Dry-run did not confirm the frozen experiment008 protocol.")
            print(json.dumps({"graph": graph, "dry_run": dry}), flush=True)

            result = run_worker(worker_arguments(graph))
            if result.get("status") != "complete":
                raise RuntimeError(f"Worker did not complete {graph}: {result}")
            verification = verify_published_graph(verify_arguments(graph))
            if verification.get("status") != "passed":
                raise RuntimeError(
                    f"Remote EVA/rounding replay failed for {graph}: {verification.get('errors')}"
                )
            atomic_json(EVIDENCE / (graph + "-verification.json"), verification)
            entry.update(
                status="passed",
                acquisition=acquired,
                result=result.get("status"),
                verification=verification.get("status"),
            )
        except Exception as exc:
            entry.update(
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            print(entry["traceback"], flush=True)
        summary["graphs"].append(entry)
        atomic_json(EVIDENCE / "graph-status.json", summary)

    return 0 if all(e["status"] == "passed" for e in summary["graphs"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
