"""Eight-VM preflight capture and exact graph-shard validation.

Preflight performs no graph solve. It checks the Windows Conda runtime, physical
CUDA availability, CPU capacity, NTP synchronization, source identity and the
deterministic G-Set/SNAP worker plans before a campaign may start.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil

from ..benchmarks.registry import ROOT
from ..eva.backend_selection import require_physical_cuda
from ..provenance import collect_environment, collect_hardware
from .worker import run_worker


EXPECTED_METHODS = ["gw", "kmeans_nm", "hs", "chs", "phs32", "phs96"]
EXPECTED_SEED_IDS = list(range(31))


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
    except Exception:
        return None


def _expose_standard_nvidia_smi_path() -> None:
    if os.name != "nt" or shutil.which("nvidia-smi"):
        return
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    windows = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    candidates = (
        program_files / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        windows / "System32" / "nvidia-smi.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            os.environ["PATH"] = str(candidate.parent) + os.pathsep + os.environ.get("PATH", "")
            return


def _worker_args(
    benchmark: str, worker_index: int, campaign_id: str,
    publication_branch: str, base_branch: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        benchmark=benchmark,
        graphs="all",
        campaign_id=campaign_id,
        worker_id=platform.node(),
        worker_index=int(worker_index),
        worker_count=8,
        max_graphs=None,
        seeds=31,
        seed_ids=None,
        master_seed=2026,
        threads=32,
        storage="resident",
        local_root=ROOT / "runs",
        remote="origin",
        branch=publication_branch,
        base_branch=base_branch,
        fetch_missing=False,
        dry_run=True,
        eva_checkpoint_seconds=300.0,
        rounding_checkpoint_rounds=10,
        rounding_checkpoint_seconds=30.0,
        rounding_max_seconds=None,
        patience_iterations=None,
        patience_seconds=None,
        biqmac_max_seconds=None,
        monitor_interval_seconds=1.0,
        reassign_graphs=None,
    )


def capture_worker_preflight(
    *, worker_index: int, campaign_id: str, publication_branch: str,
    base_branch: str, expected_source_sha: str | None = None,
) -> dict:
    """Capture one runner's readiness and dry-run plans for both benchmarks."""
    errors: list[str] = []
    machine_id = platform.node()
    runner_name = os.environ.get("RUNNER_NAME") or machine_id

    source_commit_sha = _git("rev-parse", "HEAD")
    source_status = _git("status", "--porcelain")
    source_working_tree_clean = source_status == ""
    if not source_commit_sha:
        errors.append("The checkout is not a Git repository with a readable HEAD.")
    if expected_source_sha and source_commit_sha != expected_source_sha:
        errors.append(
            f"Source SHA mismatch: checked out {source_commit_sha}, expected {expected_source_sha}."
        )
    if not source_working_tree_clean:
        errors.append(f"Source working tree is not clean: {source_status!r}")

    try:
        affinity = psutil.Process().cpu_affinity()
        cpu_affinity_count = len(affinity)
    except Exception as exc:
        cpu_affinity_count = 0
        errors.append(f"Could not inspect process CPU affinity: {type(exc).__name__}: {exc}")
    if cpu_affinity_count < 32:
        errors.append(
            f"At least 32 logical CPUs are required; this process can access {cpu_affinity_count}."
        )

    try:
        from numba import get_num_threads
        numba_threads = int(get_num_threads())
    except Exception as exc:
        numba_threads = 0
        errors.append(f"Could not inspect Numba thread capacity: {type(exc).__name__}: {exc}")
    if numba_threads < 32:
        errors.append(f"NUMBA_NUM_THREADS must provide 32 workers; active Numba threads={numba_threads}.")

    try:
        cuda_preflight = require_physical_cuda()
    except Exception as exc:
        cuda_preflight = {
            "cuda_available": False,
            "cuda_is_physical": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        errors.append(f"Physical NVIDIA CUDA preflight failed: {cuda_preflight['error']}")

    _expose_standard_nvidia_smi_path()
    try:
        hardware = collect_hardware()
    except Exception as exc:
        hardware = {"error": f"{type(exc).__name__}: {exc}"}
        errors.append(f"Hardware inventory failed: {hardware['error']}")

    clock = hardware.get("clock", {}) if isinstance(hardware, dict) else {}
    if clock.get("ntp_sync_status") != "synchronized":
        errors.append(
            "Windows time is not confirmed synchronized by w32tm; "
            f"status={clock.get('ntp_sync_status')!r}, source={clock.get('ntp_source')!r}."
        )
    gpu_inventory = hardware.get("gpu", {}) if isinstance(hardware, dict) else {}
    if not gpu_inventory.get("nvidia_smi"):
        errors.append("nvidia-smi did not provide a physical GPU/driver inventory.")

    try:
        environment = collect_environment(ROOT)
    except Exception as exc:
        environment = {"error": f"{type(exc).__name__}: {exc}"}
        errors.append(f"Python environment inventory failed: {environment['error']}")
    if not environment.get("pip_freeze_sha256"):
        errors.append("The Conda environment's Python package fingerprint could not be computed.")

    runtime_dlls = []
    dll_dir = Path(sys.prefix) / "Library" / "bin"
    if dll_dir.is_dir():
        runtime_dlls = sorted(path.name for path in dll_dir.glob("cudart64_*.dll"))
    software_payload = {
        "python_version": platform.python_version(),
        "pip_freeze_sha256": environment.get("pip_freeze_sha256"),
        "cuda_runtime_dlls": runtime_dlls,
        "numba_threads": numba_threads,
    }
    software_stack_sha256 = hashlib.sha256(
        json.dumps(software_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    plans = {}
    for benchmark in ("gset", "snap_dimacs10"):
        try:
            plan = run_worker(_worker_args(
                benchmark, worker_index, campaign_id, publication_branch, base_branch
            ))
            plans[benchmark] = plan
            if plan.get("status") != "dry_run":
                errors.append(f"{benchmark} did not return a dry-run plan.")
            if plan.get("source_working_tree_clean") is not True:
                errors.append(f"{benchmark} dry-run detected a dirty source tree.")
        except Exception as exc:
            plans[benchmark] = {"error": f"{type(exc).__name__}: {exc}"}
            errors.append(f"{benchmark} worker dry-run failed: {plans[benchmark]['error']}")

    return {
        "schema_version": 1,
        "worker_index": int(worker_index),
        "worker_count": 8,
        "machine_id": machine_id,
        "runner_name": runner_name,
        "source_commit_sha": source_commit_sha,
        "source_working_tree_clean": source_working_tree_clean,
        "cpu_affinity_count": cpu_affinity_count,
        "numba_threads": numba_threads,
        "cuda_preflight": cuda_preflight,
        "hardware": hardware,
        "environment": environment,
        "software_payload": software_payload,
        "software_stack_sha256": software_stack_sha256,
        "plans": plans,
        "preflight_errors": errors,
    }


def load_graph_names(registry_path: str | Path) -> list[str]:
    with Path(registry_path).open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: int(row["graph_id"]))
    return [row["name"] for row in rows]


def validate_eight_vm_preflight(
    records: list[dict], *, expected_source_sha: str, campaign_id: str,
    publication_branch: str, gset_names: list[str], snap_names: list[str],
    worker_count: int = 8,
) -> dict:
    """Validate unique physical hosts, common environment and exact shard coverage."""
    errors: list[str] = []
    if worker_count != 8:
        errors.append(f"The current campaign requires exactly eight workers, got {worker_count}.")
    if len(records) != worker_count:
        errors.append(f"Expected {worker_count} preflight records, found {len(records)}.")

    by_index = {}
    for record in records:
        index = record.get("worker_index")
        if index in by_index:
            errors.append(f"Duplicate worker index: {index}.")
        else:
            by_index[index] = record
    valid_indices = {index for index in by_index if isinstance(index, int)}
    if valid_indices != set(range(worker_count)):
        errors.append(f"Worker indices must be exactly 0..{worker_count - 1}; found {sorted(valid_indices)}.")

    machine_ids = [str(record.get("machine_id", "")).casefold() for record in records]
    runner_names = [str(record.get("runner_name", "")).casefold() for record in records]
    if any(not value for value in machine_ids) or len(set(machine_ids)) != len(machine_ids):
        errors.append("The eight preflight jobs must run on eight distinct non-empty machine names.")
    if any(not value for value in runner_names) or len(set(runner_names)) != len(runner_names):
        errors.append("The eight preflight jobs must use eight distinct non-empty GitHub runner names.")

    software_hashes = {record.get("software_stack_sha256") for record in records}
    if len(software_hashes) != 1 or None in software_hashes:
        errors.append("All eight VMs must have an identical Python/CUDA software-stack fingerprint.")

    campaign_identities = {"gset": set(), "snap_dimacs10": set()}
    for index in range(worker_count):
        record = by_index.get(index)
        if record is None:
            continue
        if record.get("source_commit_sha") != expected_source_sha:
            errors.append(f"Worker {index} checked out a different source commit.")
        if record.get("source_working_tree_clean") is not True:
            errors.append(f"Worker {index} source working tree is not clean.")
        if record.get("worker_count") != worker_count:
            errors.append(f"Worker {index} reports worker_count={record.get('worker_count')}, expected {worker_count}.")
        if int(record.get("cpu_affinity_count") or 0) < 32:
            errors.append(f"Worker {index} has fewer than 32 available logical CPUs.")
        if int(record.get("numba_threads") or 0) < 32:
            errors.append(f"Worker {index} has fewer than 32 configured Numba threads.")
        cuda = record.get("cuda_preflight", {})
        if cuda.get("cuda_available") is not True or cuda.get("cuda_is_physical") is not True:
            errors.append(f"Worker {index} does not have a verified physical NVIDIA CUDA device.")
        if int(cuda.get("free_device_bytes") or 0) <= 0 or int(cuda.get("total_device_bytes") or 0) <= 0:
            errors.append(f"Worker {index} reports invalid CUDA memory information.")
        hardware = record.get("hardware", {})
        if hardware.get("clock", {}).get("ntp_sync_status") != "synchronized":
            errors.append(f"Worker {index} Windows clock is not confirmed synchronized.")
        if not hardware.get("gpu", {}).get("nvidia_smi"):
            errors.append(f"Worker {index} is missing nvidia-smi GPU/driver inventory.")
        errors.extend(f"Worker {index}: {message}" for message in (record.get("preflight_errors") or []))

        for benchmark, expected_names in (("gset", gset_names), ("snap_dimacs10", snap_names)):
            plan = record.get("plans", {}).get(benchmark, {})
            if plan.get("status") != "dry_run":
                errors.append(f"Worker {index} has no valid {benchmark} dry-run plan.")
                continue
            if plan.get("campaign_id") != campaign_id:
                errors.append(f"Worker {index} {benchmark} plan has the wrong campaign ID.")
            if plan.get("worker_index") != index or plan.get("worker_count") != worker_count:
                errors.append(f"Worker {index} {benchmark} plan has inconsistent worker identity.")
            if plan.get("source_commit_sha") != expected_source_sha or plan.get("source_working_tree_clean") is not True:
                errors.append(f"Worker {index} {benchmark} plan is not bound to the clean expected source.")
            if plan.get("seed_ids") != EXPECTED_SEED_IDS:
                errors.append(f"Worker {index} {benchmark} plan does not use seed IDs 0..30.")
            if plan.get("methods") != EXPECTED_METHODS:
                errors.append(f"Worker {index} {benchmark} plan does not include the six canonical methods.")
            if plan.get("rounding_workers") != 32 or plan.get("required_eva_backend") != "cuda" or plan.get("cpu_fallback") is not False:
                errors.append(f"Worker {index} {benchmark} plan changes the 32-thread/CUDA-only execution policy.")
            if plan.get("expected_trajectories_per_graph") != 186:
                errors.append(f"Worker {index} {benchmark} plan does not contain 31 seeds x six methods.")
            if plan.get("publication_branch") != publication_branch:
                errors.append(f"Worker {index} {benchmark} plan has a different publication branch.")
            expected_shard = expected_names[index::worker_count]
            if plan.get("assigned_graphs") != expected_shard:
                errors.append(
                    f"Worker {index} {benchmark} shard differs from registry-order round robin: "
                    f"expected {expected_shard}, got {plan.get('assigned_graphs')}."
                )
            campaign_identities[benchmark].add(plan.get("campaign_identity_sha256"))

    for benchmark, identities in campaign_identities.items():
        if len(identities) != 1 or None in identities:
            errors.append(f"The eight {benchmark} workers do not share one campaign identity.")

    if errors:
        raise ValueError("Eight-VM preflight failed:\n- " + "\n- ".join(errors))

    ordered = [by_index[index] for index in range(worker_count)]
    return {
        "status": "passed",
        "worker_count": worker_count,
        "source_commit_sha": expected_source_sha,
        "campaign_id": campaign_id,
        "publication_branch": publication_branch,
        "machine_ids": [record["machine_id"] for record in ordered],
        "runner_names": [record["runner_name"] for record in ordered],
        "software_stack_sha256": next(iter(software_hashes)),
        "campaign_identity_sha256": {
            benchmark: next(iter(campaign_identities[benchmark]))
            for benchmark in ("gset", "snap_dimacs10")
        },
        "graph_counts": {"gset": len(gset_names), "snap_dimacs10": len(snap_names)},
        "shard_sizes": {
            "gset": [len(gset_names[index::worker_count]) for index in range(worker_count)],
            "snap_dimacs10": [len(snap_names[index::worker_count]) for index in range(worker_count)],
        },
    }


def load_preflight_records(directory: str | Path) -> list[dict]:
    root = Path(directory)
    records = []
    for path in sorted(root.glob("preflight-*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8-sig")))
    return records
