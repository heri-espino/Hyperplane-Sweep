"""Read-only validation of the eight self-hosted Windows VM execution pool.

This module performs no graph solve and never changes the Conda environment.
Each runner records its own physical CUDA, hardware, software and worker-shard
receipt; the aggregate gate requires eight distinct, homogeneous machines.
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

from ..benchmarks.identity import source_fingerprint
from ..benchmarks.registry import ROOT
from ..eva.backend_selection import require_physical_cuda
from ..provenance import collect_environment, collect_hardware
from .campaign import _stable_environment_fingerprint, _stable_hardware_fingerprint
from .publishing import assign_static_shard
from .worker import run_worker


WORKER_COUNT = 8
EXPECTED_METHODS = ["gw", "kmeans_nm", "hs", "chs", "phs32", "phs96"]
EXPECTED_SEED_IDS = list(range(31))


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
    except Exception:
        return None


def _expose_standard_nvidia_smi_path() -> None:
    """Expose the standard NVIDIA utility path without changing machine state."""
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
    benchmark: str,
    worker_index: int,
    campaign_id: str,
    publication_branch: str,
    base_branch: str,
    machine_id: str,
) -> SimpleNamespace:
    """Construct the canonical full-cohort dry-run plan for one worker."""
    return SimpleNamespace(
        benchmark=benchmark,
        graphs="all",
        campaign_id=campaign_id,
        worker_id=machine_id,
        worker_index=int(worker_index),
        worker_count=WORKER_COUNT,
        max_graphs=None,
        seeds=31,
        seed_ids=None,
        master_seed=2026,
        threads=32,
        storage="resident",
        local_root=Path(os.environ.get("LOCALAPPDATA", str(ROOT))) / "Hyperplane-Sweep" / "runs",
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


def load_graph_names(registry_path: str | Path) -> list[str]:
    with Path(registry_path).open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: int(row["graph_id"]))
    return [row["name"] for row in rows]


def _validate_worker_plan(
    plan: dict,
    *,
    benchmark: str,
    worker_index: int,
    campaign_id: str,
    publication_branch: str,
    expected_source_sha: str | None,
    errors: list[str],
) -> None:
    registry_name = "gset.csv" if benchmark == "gset" else "snap_dimacs10.csv"
    expected_names = load_graph_names(ROOT / "configs" / "datasets" / registry_name)
    expected_shard = assign_static_shard(expected_names, worker_index, WORKER_COUNT)
    if plan.get("status") != "dry_run":
        errors.append(f"{benchmark} did not return a dry-run worker plan.")
    if plan.get("campaign_id") != campaign_id:
        errors.append(f"{benchmark} dry-run has the wrong campaign ID.")
    if plan.get("worker_index") != worker_index or plan.get("worker_count") != WORKER_COUNT:
        errors.append(f"{benchmark} dry-run has an inconsistent worker index/count.")
    if expected_source_sha and plan.get("source_commit_sha") != expected_source_sha:
        errors.append(f"{benchmark} dry-run is bound to a different source commit.")
    if plan.get("source_working_tree_clean") is not True:
        errors.append(f"{benchmark} dry-run detected a dirty source checkout.")
    if plan.get("seed_ids") != EXPECTED_SEED_IDS:
        errors.append(f"{benchmark} dry-run does not use seed IDs 0..30.")
    if plan.get("methods") != EXPECTED_METHODS:
        errors.append(f"{benchmark} dry-run does not contain the six canonical methods.")
    if (
        plan.get("rounding_workers") != 32
        or plan.get("required_eva_backend") != "cuda"
        or plan.get("cpu_fallback") is not False
    ):
        errors.append(f"{benchmark} dry-run changes the 32-thread/CUDA-only policy.")
    if plan.get("expected_trajectories_per_graph") != 186:
        errors.append(f"{benchmark} dry-run does not contain 31 seeds x six methods.")
    if plan.get("publication_branch") != publication_branch:
        errors.append(f"{benchmark} dry-run has a different publication branch.")
    if plan.get("assigned_graphs") != expected_shard:
        errors.append(
            f"{benchmark} worker {worker_index} shard differs from registry-order "
            f"round robin: expected {expected_shard}, got {plan.get('assigned_graphs')}."
        )


def capture_worker_preflight(
    *,
    worker_index: int,
    runner_label: str,
    campaign_id: str,
    publication_branch: str,
    base_branch: str,
    expected_source_sha: str | None = None,
    expected_machine_id: str | None = None,
) -> dict:
    """Capture a read-only physical-runner receipt and both benchmark dry runs."""
    errors: list[str] = []
    worker_index = int(worker_index)
    machine_id = platform.node()
    runner_name = (os.environ.get("RUNNER_NAME") or "").strip()
    runner_label = str(runner_label).strip()
    if not 0 <= worker_index < WORKER_COUNT:
        errors.append(f"worker_index must be in 0..7; got {worker_index}.")
    if not runner_name:
        errors.append("GitHub RUNNER_NAME was not supplied to the preflight process.")
    if not runner_label:
        errors.append("A unique custom runner label was not supplied.")
    if expected_machine_id and machine_id.casefold() != expected_machine_id.strip().casefold():
        errors.append(
            f"Runner label {runner_label!r} resolved to machine {machine_id!r}, "
            f"expected {expected_machine_id!r}."
        )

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

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if not conda_prefix:
        errors.append("CONDA_PREFIX is missing; Python was not launched through the existing Conda environment.")
    else:
        if Path(conda_prefix).name.casefold() != "hyperplane-sweep":
            errors.append(f"Expected the existing hyperplane-sweep Conda environment, got {conda_prefix!r}.")
        try:
            if Path(sys.prefix).resolve() != Path(conda_prefix).resolve():
                errors.append(
                    f"Python prefix {sys.prefix!r} does not match active Conda prefix {conda_prefix!r}."
                )
        except OSError as exc:
            errors.append(f"Could not resolve the active Conda prefix: {exc}")

    try:
        cpu_affinity_count = len(psutil.Process().cpu_affinity())
    except Exception as exc:
        cpu_affinity_count = 0
        errors.append(f"Could not inspect CPU affinity: {type(exc).__name__}: {exc}")
    if cpu_affinity_count < 32:
        errors.append(f"At least 32 logical CPUs are required; this process can access {cpu_affinity_count}.")

    try:
        from numba import get_num_threads, config as numba_config
        numba_threads = int(get_num_threads())
        numba_threads_max = int(numba_config.NUMBA_NUM_THREADS)
    except Exception as exc:
        numba_threads = numba_threads_max = 0
        errors.append(f"Could not inspect Numba thread capacity: {type(exc).__name__}: {exc}")
    if numba_threads < 32 or numba_threads_max < 32:
        errors.append(
            f"NUMBA_NUM_THREADS must support 32 workers; active={numba_threads}, maximum={numba_threads_max}."
        )
    if os.environ.get("NUMBA_NUM_THREADS") != "32":
        errors.append("NUMBA_NUM_THREADS must be set to exactly 32 before Python starts.")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        errors.append("OPENBLAS_NUM_THREADS must be set to exactly 1 before Python starts.")
    if os.name == "nt" and os.environ.get("CONDA_DLL_SEARCH_MODIFICATION_ENABLE") != "1":
        errors.append("CONDA_DLL_SEARCH_MODIFICATION_ENABLE must be set to 1 on Windows.")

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
    if not isinstance(hardware.get("cpu"), dict) or not isinstance(hardware.get("gpu"), dict):
        errors.append("Hardware inventory is incomplete.")
    if hardware.get("clock", {}).get("ntp_sync_status") != "synchronized":
        errors.append(
            "Windows time is not confirmed synchronized by w32tm; "
            f"status={hardware.get('clock', {}).get('ntp_sync_status')!r}, "
            f"source={hardware.get('clock', {}).get('ntp_source')!r}."
        )
    gpu_inventory = hardware.get("gpu", {})
    if not gpu_inventory.get("nvidia_smi"):
        errors.append("nvidia-smi did not provide a physical GPU/driver inventory.")
    if gpu_inventory.get("cuda_runtime", {}).get("available") is not True:
        errors.append("The CUDA runtime is not available inside the selected Conda environment.")

    try:
        environment = collect_environment(ROOT, source_fingerprint=source_fingerprint())
    except Exception as exc:
        environment = {"error": f"{type(exc).__name__}: {exc}"}
        errors.append(f"Python/Conda environment inventory failed: {environment['error']}")
    if not environment.get("pip_freeze_sha256"):
        errors.append("The Python package fingerprint could not be computed.")
    if not environment.get("conda_explicit_lock_sha256"):
        errors.append(
            "The exact Conda explicit package lock could not be captured; "
            f"error={environment.get('conda_explicit_lock_error')!r}."
        )
    if environment.get("git", {}).get("working_tree_clean") is not True:
        errors.append("The environment inventory does not confirm a clean source checkout.")

    try:
        hardware_fingerprint_sha256 = _stable_hardware_fingerprint(hardware)
    except Exception as exc:
        hardware_fingerprint_sha256 = None
        errors.append(f"Could not compute the stable hardware fingerprint: {type(exc).__name__}: {exc}")
    try:
        environment_fingerprint_sha256 = _stable_environment_fingerprint(environment)
    except Exception as exc:
        environment_fingerprint_sha256 = None
        errors.append(f"Could not compute the stable environment fingerprint: {type(exc).__name__}: {exc}")

    plans = {}
    if 0 <= worker_index < WORKER_COUNT:
        for benchmark in ("gset", "snap_dimacs10"):
            try:
                plan = run_worker(_worker_args(
                    benchmark,
                    worker_index,
                    campaign_id,
                    publication_branch,
                    base_branch,
                    machine_id,
                ))
                plans[benchmark] = plan
                _validate_worker_plan(
                    plan,
                    benchmark=benchmark,
                    worker_index=worker_index,
                    campaign_id=campaign_id,
                    publication_branch=publication_branch,
                    expected_source_sha=expected_source_sha,
                    errors=errors,
                )
            except Exception as exc:
                plans[benchmark] = {"error": f"{type(exc).__name__}: {exc}"}
                errors.append(f"{benchmark} worker dry-run failed: {plans[benchmark]['error']}")

    # The raw executable path can contain a user profile name; retain only the
    # Conda environment name in this shareable receipt.
    environment_for_receipt = dict(environment)
    python_info = dict(environment_for_receipt.get("python") or {})
    python_info.pop("executable", None)
    environment_for_receipt["python"] = python_info

    return {
        "schema_version": 1,
        "worker_index": worker_index,
        "worker_count": WORKER_COUNT,
        "runner_label": runner_label,
        "runner_name": runner_name,
        "machine_id": machine_id,
        "expected_machine_id": expected_machine_id or None,
        "source_commit_sha": source_commit_sha,
        "source_working_tree_clean": source_working_tree_clean,
        "conda_environment_name": Path(conda_prefix).name if conda_prefix else None,
        "python_version": platform.python_version(),
        "cpu_affinity_count": cpu_affinity_count,
        "numba_threads": numba_threads,
        "numba_threads_max": numba_threads_max,
        "cuda_preflight": cuda_preflight,
        "hardware": hardware,
        "hardware_fingerprint_sha256": hardware_fingerprint_sha256,
        "environment": environment_for_receipt,
        "environment_fingerprint_sha256": environment_fingerprint_sha256,
        "plans": plans,
        "preflight_errors": errors,
    }


def validate_eight_vm_preflight(
    records: list[dict],
    *,
    targets: list[dict] | None = None,
    expected_source_sha: str = "",
    campaign_id: str,
    publication_branch: str,
    gset_names: list[str],
    snap_names: list[str],
) -> dict:
    """Validate explicit label-to-worker mapping, homogeneous hosts and exact shards."""
    errors: list[str] = []
    if targets is None:
        targets = [
            {
                "worker_index": record.get("worker_index"),
                "runner_label": record.get("runner_label"),
                "expected_machine_id": record.get("expected_machine_id"),
            }
            for record in records
        ]
    if len(targets) != WORKER_COUNT:
        errors.append(f"Exactly eight VM targets are required; received {len(targets)}.")

    targets_by_index = {}
    labels = []
    for target in targets:
        try:
            index = int(target["worker_index"])
            label = str(target["runner_label"]).strip()
        except Exception:
            errors.append(f"Invalid VM target entry: {target!r}")
            continue
        if index in targets_by_index:
            errors.append(f"Worker index {index} appears more than once in the target map.")
        if not 0 <= index < WORKER_COUNT:
            errors.append(f"Worker index {index} is outside 0..7.")
        if not label:
            errors.append(f"Worker index {index} has an empty custom runner label.")
        targets_by_index[index] = target
        labels.append(label.casefold())
    if sorted(targets_by_index) != list(range(WORKER_COUNT)):
        errors.append("The target map must contain every worker index 0..7 exactly once.")
    if len(labels) != len(set(labels)):
        errors.append("Each VM must have a distinct custom runner label.")

    records_by_index = {}
    for record in records:
        try:
            index = int(record["worker_index"])
        except Exception:
            errors.append(f"Preflight receipt has no valid worker index: {record.get('machine_id')!r}.")
            continue
        if index in records_by_index:
            errors.append(f"More than one preflight receipt was produced for worker index {index}.")
        records_by_index[index] = record
    if len(records) != WORKER_COUNT:
        errors.append(f"Expected eight preflight receipts, found {len(records)}.")
    if sorted(records_by_index) != list(range(WORKER_COUNT)):
        errors.append("Preflight receipts do not cover worker indices 0..7 exactly once.")

    machine_ids = [str(record.get("machine_id", "")).strip() for record in records]
    runner_names = [str(record.get("runner_name", "")).strip() for record in records]
    if any(not value for value in machine_ids) or len({value.casefold() for value in machine_ids}) != len(machine_ids):
        errors.append("All eight jobs must execute on eight distinct non-empty physical machine names.")
    if any(not value for value in runner_names) or len({value.casefold() for value in runner_names}) != len(runner_names):
        errors.append("All eight jobs must execute on eight distinct GitHub runner names.")

    hardware_hashes = {record.get("hardware_fingerprint_sha256") for record in records}
    environment_hashes = {record.get("environment_fingerprint_sha256") for record in records}
    if len(hardware_hashes) != 1 or None in hardware_hashes:
        errors.append("All eight VMs must have an identical stable hardware fingerprint.")
    if len(environment_hashes) != 1 or None in environment_hashes:
        errors.append("All eight VMs must have an identical Python/Conda/CUDA environment fingerprint.")

    graph_assignments = {"gset": {}, "snap_dimacs10": {}}
    for index in range(WORKER_COUNT):
        graph_assignments["gset"][str(index)] = assign_static_shard(gset_names, index, WORKER_COUNT)
        graph_assignments["snap_dimacs10"][str(index)] = assign_static_shard(snap_names, index, WORKER_COUNT)

    for index in range(WORKER_COUNT):
        record = records_by_index.get(index)
        target = targets_by_index.get(index)
        if record is None or target is None:
            continue
        machine_id = str(record.get("machine_id", "<unknown>"))
        expected_label = str(target.get("runner_label", "")).strip()
        expected_machine = str(target.get("expected_machine_id") or "").strip()
        if record.get("runner_label") != expected_label:
            errors.append(f"{machine_id} was scheduled by label {record.get('runner_label')!r}, expected {expected_label!r}.")
        if expected_machine and machine_id.casefold() != expected_machine.casefold():
            errors.append(f"Runner label {expected_label!r} resolved to {machine_id!r}, expected {expected_machine!r}.")
        if record.get("source_commit_sha") != expected_source_sha:
            errors.append(f"{machine_id} checked out a different source commit.")
        if record.get("source_working_tree_clean") is not True:
            errors.append(f"{machine_id} source working tree is not clean.")
        if record.get("worker_count") != WORKER_COUNT:
            errors.append(f"{machine_id} reports worker_count={record.get('worker_count')}, expected eight.")
        if record.get("conda_environment_name") != "hyperplane-sweep":
            errors.append(f"{machine_id} did not use the existing hyperplane-sweep Conda environment.")
        if int(record.get("cpu_affinity_count") or 0) < 32:
            errors.append(f"{machine_id} has fewer than 32 available logical CPUs.")
        if int(record.get("numba_threads") or 0) < 32 or int(record.get("numba_threads_max") or 0) < 32:
            errors.append(f"{machine_id} has fewer than 32 configured Numba threads.")
        cuda = record.get("cuda_preflight", {})
        if cuda.get("cuda_available") is not True or cuda.get("cuda_is_physical") is not True:
            errors.append(f"{machine_id} does not have a verified physical NVIDIA CUDA device.")
        if int(cuda.get("free_device_bytes") or 0) <= 0 or int(cuda.get("total_device_bytes") or 0) <= 0:
            errors.append(f"{machine_id} reports invalid CUDA memory information.")
        hardware = record.get("hardware", {})
        if hardware.get("clock", {}).get("ntp_sync_status") != "synchronized":
            errors.append(f"{machine_id} Windows clock is not confirmed synchronized.")
        gpu = hardware.get("gpu", {})
        if not gpu.get("nvidia_smi") or gpu.get("cuda_runtime", {}).get("available") is not True:
            errors.append(f"{machine_id} is missing physical GPU/driver or CUDA runtime evidence.")
        environment = record.get("environment", {})
        if not environment.get("conda_explicit_lock_sha256"):
            errors.append(f"{machine_id} is missing its explicit Conda package-lock SHA-256.")
        errors.extend(f"{machine_id}: {message}" for message in (record.get("preflight_errors") or []))

        plans = record.get("plans") or {}
        for benchmark, names in (("gset", gset_names), ("snap_dimacs10", snap_names)):
            plan = plans.get(benchmark)
            if not isinstance(plan, dict):
                errors.append(f"{machine_id} has no {benchmark} worker dry-run plan.")
                continue
            if plan.get("status") != "dry_run":
                errors.append(f"{machine_id} {benchmark} did not return a dry-run plan.")
            if plan.get("campaign_id") != campaign_id:
                errors.append(f"{machine_id} {benchmark} plan has the wrong campaign ID.")
            if plan.get("worker_index") != index or plan.get("worker_count") != WORKER_COUNT:
                errors.append(f"{machine_id} {benchmark} plan has the wrong worker identity.")
            if plan.get("source_commit_sha") != expected_source_sha or plan.get("source_working_tree_clean") is not True:
                errors.append(f"{machine_id} {benchmark} plan is not bound to the clean expected source.")
            if plan.get("seed_ids") != EXPECTED_SEED_IDS or plan.get("methods") != EXPECTED_METHODS:
                errors.append(f"{machine_id} {benchmark} plan changes the 31-seed/six-method design.")
            if (
                plan.get("rounding_workers") != 32
                or plan.get("required_eva_backend") != "cuda"
                or plan.get("cpu_fallback") is not False
                or plan.get("expected_trajectories_per_graph") != 186
            ):
                errors.append(f"{machine_id} {benchmark} plan changes the 32-thread/CUDA-only policy.")
            if plan.get("publication_branch") != publication_branch:
                errors.append(f"{machine_id} {benchmark} plan has a different publication branch.")
            expected_shard = names[index::WORKER_COUNT]
            if plan.get("assigned_graphs") != expected_shard:
                errors.append(
                    f"{machine_id} {benchmark} shard differs from registry-order round robin: "
                    f"expected {expected_shard}, got {plan.get('assigned_graphs')}."
                )

    if errors:
        raise ValueError("Eight-VM preflight failed:\n- " + "\n- ".join(errors))

    return {
        "status": "passed",
        "worker_count": WORKER_COUNT,
        "source_commit_sha": expected_source_sha,
        "campaign_id": campaign_id,
        "publication_branch": publication_branch,
        "machine_worker_map": {
            str(index): records_by_index[index]["machine_id"] for index in range(WORKER_COUNT)
        },
        "runner_label_map": {
            str(index): {
                "runner_label": targets_by_index[index]["runner_label"],
                "runner_name": records_by_index[index]["runner_name"],
                "machine_id": records_by_index[index]["machine_id"],
            }
            for index in range(WORKER_COUNT)
        },
        "hardware_fingerprint_sha256": next(iter(hardware_hashes)),
        "environment_fingerprint_sha256": next(iter(environment_hashes)),
        "graph_counts": {"gset": len(gset_names), "snap_dimacs10": len(snap_names)},
        "graph_assignments": graph_assignments,
        "shard_sizes": {
            "gset": [len(graph_assignments["gset"][str(index)]) for index in range(WORKER_COUNT)],
            "snap_dimacs10": [len(graph_assignments["snap_dimacs10"][str(index)]) for index in range(WORKER_COUNT)],
        },
    }


def load_preflight_records(directory: str | Path) -> list[dict]:
    root = Path(directory)
    records = []
    for path in sorted(root.glob("preflight-*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8-sig")))
    return records
