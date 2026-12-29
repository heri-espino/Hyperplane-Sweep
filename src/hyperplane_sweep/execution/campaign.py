"""Reproducible benchmark campaign runner with immutable run manifests."""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
import psutil
from numba import set_num_threads, get_num_threads

from ..benchmarks.registry import ROOT, resolve_graphs, load_graph
from ..benchmarks.runner import run_graph
from ..benchmarks.persistence import atomic_json, atomic_text, build_artifact_manifest, sha256
from ..benchmarks.verification import verify_campaign
from ..benchmarks.reporting import build_report
from ..benchmarks.identity import source_fingerprint
from ..eva import EVAConfig, benchmark_rank
from ..rounding import RoundingConfig, METHODS
from ..provenance import collect_hardware, collect_environment, ResourceMonitor


PROTOCOL_PATH = ROOT / "configs/protocol.yaml"


def _sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _stable_hardware_fingerprint(hardware):
    stable = {
        "platform": hardware.get("platform"),
        "cpu": {k: hardware.get("cpu", {}).get(k) for k in ("model", "physical_cores", "logical_cores")},
        "memory_total_bytes": hardware.get("memory", {}).get("total_bytes"),
        "gpu": hardware.get("gpu", {}).get("nvidia_smi"),
        "cuda_runtime": {
            key: hardware.get("gpu", {}).get("cuda_runtime", {}).get(key)
            for key in ("available", "implementation", "device_name", "compute_capability")
        },
    }
    return _sha256_bytes(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode())


def _stable_environment_fingerprint(environment):
    python = environment.get("python", {})
    stable = {
        "python": {"version": python.get("version")},
        "platform": environment.get("platform"),
        "all_installed_distributions": environment.get("all_installed_distributions"),
        "pip_freeze_sha256": environment.get("pip_freeze_sha256"),
        "conda_explicit_lock_sha256": environment.get("conda_explicit_lock_sha256"),
        "project_file_sha256": environment.get("project_file_sha256"),
        "runtime": environment.get("runtime"),
    }
    return _sha256_bytes(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode())


def next_experiment_directory(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    numbers = []
    for child in base.iterdir():
        match = re.fullmatch(r"experiment(\d{3,})", child.name)
        if match and child.is_dir():
            numbers.append(int(match.group(1)))
    return base / f"experiment{max(numbers, default=0) + 1:03d}"


def _fetch_benchmark(benchmark, graphs):
    script = {
        "gset": ROOT / "scripts/fetch_gset.py",
        "snap_dimacs10": ROOT / "scripts/fetch_snap.py",
        "biqmac": ROOT / "scripts/fetch_biqmac.py",
    }[benchmark]
    cmd = [sys.executable, str(script)]
    if benchmark in ("gset", "snap_dimacs10"):
        cmd += ["--graphs", graphs]
    subprocess.run(cmd, cwd=ROOT, check=True)


def _protocol_document():
    raw = PROTOCOL_PATH.read_bytes()
    return yaml.safe_load(raw), raw


def _build_configs(benchmark, args, protocol):
    eva_spec = protocol["eva"]
    rank_policy = 100 if benchmark == "snap_dimacs10" else None
    rounding_spec = protocol["rounding"][benchmark]
    eva = EVAConfig(
        backend="cuda", storage=args.storage,
        dtype=eva_spec["factor_storage"],
        min_sweeps=int(eva_spec["min_sweeps"]),
        max_sweeps=int(eva_spec["max_sweeps"]),
        objective_window=int(eva_spec["objective_window_sweeps"]),
        relative_tolerance=float(eva_spec["relative_objective_tolerance"]),
        angular_tolerance=float(eva_spec["angular_tolerance_radians"]),
        unit_tolerance=float(eva_spec["unit_tolerance"]),
        stationarity_tolerance=float(eva_spec["stationarity_tolerance"]),
        audit_interval_sweeps=int(eva_spec.get("audit_interval_sweeps", 20)),
        checkpoint_seconds=float(args.eva_checkpoint_seconds),
        cuda_workspace_bytes=int(eva_spec.get("cuda_workspace_bytes", 134217728)),
        rank=rank_policy,
        require_cuda=True,
    )
    if benchmark == "biqmac":
        rounding = RoundingConfig(
            regime="time",
            iteration_patience=int(rounding_spec.get("iteration_patience", 10)),
            patience_seconds=float(rounding_spec.get("patience_seconds", 60.0)),
            wall_seconds=float(
                getattr(args, "biqmac_max_seconds", None)
                if getattr(args, "biqmac_max_seconds", None) is not None
                else rounding_spec["max_wall_seconds"]
            ),
            max_rounds=int(rounding_spec["max_iterations"]),
            workers=int(args.threads),
            checkpoint_every_rounds=int(args.rounding_checkpoint_rounds),
            checkpoint_seconds=float(args.rounding_checkpoint_seconds),
        )
    else:
        regime = str(rounding_spec.get("regime", "combined_patience"))
        if regime == "patience" and any(
            getattr(args, name, None) is not None
            for name in ("patience_iterations", "patience_seconds", "rounding_max_seconds")
        ):
            raise ValueError(
                "G-Set/SNAP protocol fixes iteration-only stopping in configs/protocol.yaml; "
                "stopping overrides require a new protocol and campaign ID."
            )
        rounding = RoundingConfig(
            regime=regime,
            gw_patience_enabled=bool(rounding_spec.get("gw_patience_enabled", True)),
            iteration_patience=int(
                getattr(args, "patience_iterations", None)
                if getattr(args, "patience_iterations", None) is not None
                else rounding_spec.get("iteration_patience", 10)
            ),
            patience_seconds=float(
                getattr(args, "patience_seconds", None)
                if getattr(args, "patience_seconds", None) is not None
                else rounding_spec.get("patience_seconds", 60.0)
            ),
            max_rounds=int(rounding_spec["max_iterations"]),
            wall_seconds=float(
                args.rounding_max_seconds
                if getattr(args, "rounding_max_seconds", None) is not None
                else rounding_spec.get("max_wall_seconds", 1000.0)
            ),
            workers=int(args.threads),
            checkpoint_every_rounds=int(args.rounding_checkpoint_rounds),
            checkpoint_seconds=float(args.rounding_checkpoint_seconds),
        )
    return eva, rounding


def _available_logical_processors():
    """Return logical CPUs available to this process, respecting affinity."""
    try:
        affinity = psutil.Process().cpu_affinity()
        if affinity:
            return len(affinity)
    except (AttributeError, NotImplementedError, psutil.Error, OSError):
        pass
    return int(os.cpu_count() or 1)


def _validate_cpu_workers(workers):
    workers = int(workers)
    if workers < 1:
        raise ValueError("CPU worker count must be positive")
    available = _available_logical_processors()
    if workers > available:
        raise ValueError(
            f"Requested {workers} CPU workers, but this process can access only "
            f"{available} logical processors. Set VM CPU affinity or explicitly "
            "choose a worker count supported by every campaign VM."
        )
    if workers > int(get_num_threads()):
        raise ValueError(
            f"Requested {workers} Numba threads exceeds NUMBA_NUM_THREADS={get_num_threads()}. "
            "Set NUMBA_NUM_THREADS before Python starts; do not silently cap the worker count."
        )
    return workers


class CampaignLock:
    """Atomic single-writer lock for one experiment directory."""
    def __init__(self, run_dir):
        self.path = Path(run_dir) / ".campaign.lock"
        self.token = str(uuid.uuid4())

    def __enter__(self):
        payload = {
            "token": self.token,
            "pid": os.getpid(),
            "machine": __import__("platform").node(),
            "process_create_time": __import__("psutil").Process(os.getpid()).create_time(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            try:
                owner = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                owner = {"status": "unreadable lock file"}
            # A VM may be powered off while holding the local lock. Recover it
            # only when the lock belongs to this host and the recorded process
            # identity is demonstrably gone (PID plus process creation time).
            stale = False
            if owner.get("machine") == __import__("platform").node():
                try:
                    import psutil
                    process = psutil.Process(int(owner["pid"]))
                    recorded_start = owner.get("process_create_time")
                    actual_start = process.create_time()
                    stale = recorded_start is None or abs(float(recorded_start) - float(actual_start)) > 1.0
                except psutil.NoSuchProcess:
                    stale = True
                except psutil.ZombieProcess:
                    stale = True
                except (psutil.AccessDenied, ValueError, KeyError, TypeError):
                    stale = False  # inability to prove staleness is not permission to unlock
            if stale:
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            else:
                raise RuntimeError(f"Experiment directory is locked by another or interrupted process: {owner}. "
                                   "The lock was not removed because its owner may still be active or cannot be verified.") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            owner = json.loads(self.path.read_text(encoding="utf-8"))
            if owner.get("token") == self.token:
                self.path.unlink()
        except FileNotFoundError:
            pass
        return False




def _write_manifest(path, manifest):
    path = Path(path)
    atomic_json(path, manifest)
    atomic_text(path.with_name("experiment_manifest.sha256"), f"{sha256(path)}  {path.name}\n")


def _append_event(run_dir, event, *, attempt, attempt_origin_ns, **payload):
    """Append a durable, timestamped campaign lifecycle event."""
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "process_monotonic_ns": time.perf_counter_ns(),
        "attempt_elapsed_ns": time.perf_counter_ns() - attempt_origin_ns,
        "process_id": os.getpid(),
        "attempt": int(attempt),
        "event": event,
        **payload,
    }
    path = Path(run_dir) / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _stable_dataset_record(record):
    values = record.to_dict()
    values.pop("path", None)  # local cache path is provenance, not graph identity
    return values


def run_campaign(args):
    protocol, protocol_raw = _protocol_document()
    protocol_seed_count = int(protocol["seed_policy"]["default_seed_count"])
    explicit_seed_ids = getattr(args, "seed_ids", None)
    if explicit_seed_ids is not None:
        seed_ids = [int(x.strip()) for x in explicit_seed_ids.split(",") if x.strip()] if isinstance(explicit_seed_ids, str) else list(explicit_seed_ids)
        if (not seed_ids or len(seed_ids) != len(set(seed_ids))
                or any(isinstance(x, bool) or not isinstance(x, (int,)) or x < 0 or x >= protocol_seed_count for x in seed_ids)):
            raise ValueError(f"Explicit seed IDs must be unique integers in 0..{protocol_seed_count - 1}")
    else:
        if args.seeds < 1 or args.seeds > protocol_seed_count:
            raise ValueError(
                f"Requested {args.seeds} seeds; protocol-v10 permits 1 to {protocol_seed_count} seeds, using IDs beginning at 0. "
                "A larger cohort requires a separately reviewed protocol version."
            )
        seed_ids = list(range(args.seeds))
    if isinstance(args.master_seed, bool) or args.master_seed < 0:
        raise ValueError("Master seed must be a non-negative integer")
    _validate_cpu_workers(args.threads)
    for field in ("eva_checkpoint_seconds", "rounding_checkpoint_seconds", "monitor_interval_seconds"):
        if float(getattr(args, field)) <= 0:
            raise ValueError(f"{field} must be positive")
    if int(args.rounding_checkpoint_rounds) <= 0:
        raise ValueError("rounding_checkpoint_rounds must be positive")
    if getattr(args, "rounding_max_seconds", None) is not None and args.rounding_max_seconds <= 0:
        raise ValueError("rounding_max_seconds must be positive")
    if getattr(args, "patience_iterations", None) is not None and args.patience_iterations <= 0:
        raise ValueError("patience_iterations must be positive")
    if getattr(args, "patience_seconds", None) is not None and args.patience_seconds <= 0:
        raise ValueError("patience_seconds must be positive")
    if getattr(args, "biqmac_max_seconds", None) is not None and args.biqmac_max_seconds <= 0:
        raise ValueError("biqmac_max_seconds must be positive")
    # Production campaigns must fail before downloading data or creating run output
    # when a physical NVIDIA CUDA device is unavailable. There is no CPU fallback.
    from ..eva.backend_selection import require_physical_cuda
    require_physical_cuda()
    if args.fetch_missing and args.benchmark == "biqmac" and not (ROOT / "data/cache/biqmac/manifest.json").exists():
        _fetch_benchmark(args.benchmark, args.graphs)
    records = resolve_graphs(args.benchmark, args.graphs)
    if args.fetch_missing:
        missing = [r for r in records if not Path(r.path).is_file()]
        if missing:
            _fetch_benchmark(args.benchmark, args.graphs)
        records = resolve_graphs(args.benchmark, args.graphs)
    missing = [r.name for r in records if not Path(r.path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing graph files: {missing}. Run `hyperplane-sweep fetch --benchmark {args.benchmark} --graphs {args.graphs}` "
            "or add --fetch-missing to the run command."
        )
    seed_ids = list(seed_ids)
    base = Path(args.output_base)
    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.exists() and args.resume:
            raise FileNotFoundError(f"Cannot resume missing run directory: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        if args.resume:
            raise ValueError("--resume requires --run-dir pointing to the existing experiment directory")
        run_dir = next_experiment_directory(base / args.benchmark)
        run_dir.mkdir(parents=True, exist_ok=False)

    with CampaignLock(run_dir):
        return _run_campaign_in_directory(args, protocol, protocol_raw, records, run_dir, seed_ids)


def _run_campaign_in_directory(args, protocol, protocol_raw, records, run_dir, seed_ids):
    eva_config, rounding_config = _build_configs(args.benchmark, args, protocol)
    config = {
        "benchmark": args.benchmark, "graphs": [r.name for r in records],
        "seed_count": len(seed_ids), "seed_ids": seed_ids,
        "master_seed": args.master_seed, "methods": list(METHODS),
        "backend": "cuda", "storage": args.storage, "threads": args.threads,
        "eva_config": asdict(eva_config), "rounding_config": asdict(rounding_config),
        "protocol_id": protocol["protocol_id"], "protocol_status": protocol["status"],
    }
    protocol_sha = _sha256_bytes(protocol_raw)
    manifest_path = run_dir / "experiment_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume:
            raise FileExistsError("Experiment directory already contains a manifest; use --resume or choose a new directory")
        sidecar_path = run_dir / "experiment_manifest.sha256"
        expected_sidecar = f"{sha256(manifest_path)}  {manifest_path.name}"
        if not sidecar_path.exists() or sidecar_path.read_text(encoding="utf-8").strip() != expected_sidecar:
            raise ValueError("Experiment manifest checksum sidecar is missing or invalid")
        if existing.get("protocol_sha256") != protocol_sha or existing.get("config") != config:
            raise ValueError("Resume rejected: protocol or campaign configuration differs")
        manifest = existing
    else:
        if args.resume:
            raise FileNotFoundError("Cannot resume: experiment_manifest.json is missing")
        graph_items = []
        for rec in records:
            folder = f"graphs/g{rec.graph_id:03d}-{re.sub(r'[^A-Za-z0-9._-]+', '-', rec.name)}"
            graph_items.append({"graph_id": rec.graph_id, "name": rec.name,
                                "directory": folder, "record": rec.to_dict()})
        registry_path = ROOT / "configs" / "datasets" / f"{args.benchmark}.csv"
        reference_paths = {rec.reference_registry_path for rec in records if rec.reference_registry_path}
        if len(reference_paths) != 1:
            raise ValueError(f"Expected exactly one pinned reference registry for {args.benchmark}, found {sorted(reference_paths)}")
        reference_registry_path = ROOT / next(iter(reference_paths))
        reference_registry_sha = sha256(reference_registry_path)
        if any(rec.reference_registry_sha256 != reference_registry_sha for rec in records):
            raise ValueError("Selected graph records do not share the current reference-registry SHA-256")
        dataset_manifest = {
            "schema_version": 2,
            "benchmark": args.benchmark,
            "registry_path": registry_path.relative_to(ROOT).as_posix() if registry_path.exists() else None,
            "registry_sha256": sha256(registry_path) if registry_path.exists() else None,
            "registry_snapshot": "dataset_registry.csv" if registry_path.exists() else None,
            "reference_registry_path": reference_registry_path.relative_to(ROOT).as_posix(),
            "reference_registry_sha256": reference_registry_sha,
            "reference_registry_snapshot": "reference_registry.csv",
            "selected_graphs": [_stable_dataset_record(rec) for rec in records],
            "local_input_paths": [{"graph": rec.name, "path": str(rec.path)} for rec in records],
            "seed_ids": seed_ids,
            "master_seed": int(args.master_seed),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(run_dir / "dataset_manifest.json", dataset_manifest)
        if registry_path.exists():
            shutil.copy2(registry_path, run_dir / "dataset_registry.csv")
        shutil.copy2(reference_registry_path, run_dir / "reference_registry.csv")
        manifest = {
            "schema_version": 2,
            "run_id": run_dir.name,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "initialized",
            "protocol_file": str(PROTOCOL_PATH.relative_to(ROOT)),
            "protocol_sha256": protocol_sha,
            "dataset_manifest_sha256": sha256(run_dir / "dataset_manifest.json"),
            "source_fingerprint_sha256": source_fingerprint(),
            "config": config,
            "graphs": graph_items,
        }
        shutil.copy2(PROTOCOL_PATH, run_dir / "protocol.yaml")
        _write_manifest(manifest_path, manifest)

    dataset_manifest_path = run_dir / "dataset_manifest.json"
    if not dataset_manifest_path.exists() or sha256(dataset_manifest_path) != manifest.get("dataset_manifest_sha256"):
        raise ValueError("Selected dataset manifest is missing or differs from the original campaign")
    frozen_dataset = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if frozen_dataset.get("selected_graphs") != [_stable_dataset_record(rec) for rec in records]:
        raise ValueError("Resume rejected: selected graph identities differ from the frozen dataset manifest")
    registry_snapshot = frozen_dataset.get("registry_snapshot")
    if registry_snapshot:
        snapshot_path = run_dir / registry_snapshot
        if not snapshot_path.exists() or sha256(snapshot_path) != frozen_dataset.get("registry_sha256"):
            raise ValueError("Frozen dataset registry snapshot is missing or corrupted")
        registry_path = ROOT / frozen_dataset.get("registry_path", "")
        if registry_path.exists() and sha256(registry_path) != frozen_dataset.get("registry_sha256"):
            raise ValueError("Resume rejected: current dataset registry differs from the frozen snapshot")
    reference_snapshot = frozen_dataset.get("reference_registry_snapshot")
    reference_registry_path = ROOT / frozen_dataset.get("reference_registry_path", "")
    if not reference_snapshot or not (run_dir / reference_snapshot).is_file():
        raise ValueError("Frozen benchmark reference-registry snapshot is missing")
    if sha256(run_dir / reference_snapshot) != frozen_dataset.get("reference_registry_sha256"):
        raise ValueError("Frozen benchmark reference-registry snapshot is corrupted")
    if not reference_registry_path.is_file() or sha256(reference_registry_path) != frozen_dataset.get("reference_registry_sha256"):
        raise ValueError("Resume rejected: current benchmark reference registry differs from the frozen snapshot")
    current_source_fingerprint = source_fingerprint()
    if args.resume and manifest.get("source_fingerprint_sha256") != current_source_fingerprint:
        raise ValueError("Resume rejected: source fingerprint differs from the original run")
    # Set the requested Numba worker count before capturing hardware metadata,
    # so receipts describe the effective configuration rather than the import default.
    set_num_threads(int(args.threads))
    hardware = collect_hardware()
    environment = collect_environment(ROOT, current_source_fingerprint)
    lock_path = run_dir / "environment-lock.txt"
    if args.resume and lock_path.exists():
        if sha256(lock_path) != environment.get("pip_freeze_sha256"):
            raise ValueError("Resume rejected: pip freeze lock differs from the original run")
    elif not lock_path.exists():
        lock_path.write_bytes(environment.get("pip_freeze", "").encode("utf-8"))

    conda_lock_path = run_dir / "conda-explicit-lock.txt"
    conda_lock = environment.get("conda_explicit_lock")
    if sys.platform == "win32" and not environment.get("conda_explicit_lock_sha256"):
        raise RuntimeError(
            "Windows production campaigns require an explicit Conda package lock from the existing user-owned environment."
        )
    if args.resume:
        if conda_lock is not None:
            if not conda_lock_path.is_file() or sha256(conda_lock_path) != environment.get("conda_explicit_lock_sha256"):
                raise ValueError("Resume rejected: explicit Conda package lock differs from the original run")
        elif conda_lock_path.exists():
            raise ValueError("Resume rejected: original run had a Conda lock but the current environment does not")
    elif conda_lock is not None:
        atomic_text(conda_lock_path, conda_lock)

    hardware_fp = _stable_hardware_fingerprint(hardware)
    environment_fp = _stable_environment_fingerprint(environment)
    expected_hardware_fp = getattr(args, "expected_hardware_fingerprint", None)
    expected_environment_fp = getattr(args, "expected_environment_fingerprint", None)
    if expected_hardware_fp and expected_hardware_fp != hardware_fp:
        raise RuntimeError("Runtime hardware fingerprint differs from the frozen distributed campaign")
    if expected_environment_fp and expected_environment_fp != environment_fp:
        raise RuntimeError("Runtime software/Conda fingerprint differs from the frozen distributed campaign")
    if args.resume and (run_dir / "hardware.json").exists():
        prior = json.loads((run_dir / "hardware.json").read_text(encoding="utf-8"))
        if _stable_hardware_fingerprint(prior) != hardware_fp:
            raise ValueError("Resume rejected: hardware fingerprint differs from the original run")
    else:
        atomic_json(run_dir / "hardware.json", hardware)
    if args.resume and (run_dir / "environment.json").exists():
        prior_environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
        if _stable_environment_fingerprint(prior_environment) != environment_fp:
            raise ValueError("Resume rejected: software environment fingerprint differs from the original run")
    else:
        environment_record = dict(environment)
        environment_record.pop("conda_explicit_lock", None)
        atomic_json(run_dir / "environment.json", environment_record)
    if args.resume and manifest.get("hardware_fingerprint") not in (None, hardware_fp):
        raise ValueError("Resume rejected: hardware fingerprint in campaign manifest differs")
    if args.resume and manifest.get("environment_fingerprint") not in (None, environment_fp):
        raise ValueError("Resume rejected: environment fingerprint in campaign manifest differs")
    manifest["hardware_fingerprint"] = hardware_fp
    manifest["environment_fingerprint"] = environment_fp
    _write_manifest(manifest_path, manifest)

    attempts = manifest.setdefault("execution_attempts", [])
    attempt_number = len(attempts) + 1
    execution_metadata = {
        "attempt": attempt_number,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_rounding_workers": args.threads,
        "effective_candidate_workers": args.threads,
        "effective_numba_threads": get_num_threads(),
        "available_logical_processors": _available_logical_processors(),
        "blas_threads_inside_graph_runner": 1,
        "candidate_parallelism": "persistent ThreadPoolExecutor; Numba arc kernel releases GIL; process CPU time includes worker threads",
        "backend": "cuda",
        "storage": args.storage,
        "process_id": os.getpid(),
        "monitor_interval_seconds": args.monitor_interval_seconds,
        "eva_checkpoint_seconds": args.eva_checkpoint_seconds,
        "rounding_checkpoint_every_iterations": args.rounding_checkpoint_rounds,
        "rounding_checkpoint_seconds": args.rounding_checkpoint_seconds,
        "seed_ids": seed_ids,
        "stopping_policy": asdict(rounding_config),
        "rounding_wall_budget_seconds": (
            (getattr(args, "biqmac_max_seconds", None) if getattr(args, "biqmac_max_seconds", None) is not None else protocol["rounding"]["biqmac"]["max_wall_seconds"])
            if args.benchmark == "biqmac" else
            (args.rounding_max_seconds if getattr(args, "rounding_max_seconds", None) is not None else protocol["rounding"][args.benchmark].get("max_wall_seconds"))
        ),
        "status": "running",
    }
    attempts.append(execution_metadata.copy())
    atomic_json(run_dir / f"execution-attempt{attempt_number:03d}.json", execution_metadata)
    atomic_json(run_dir / "execution.json", {"attempts": attempts})
    attempt_origin_ns = time.perf_counter_ns()
    def event_callback(event, **payload):
        _append_event(run_dir, event, attempt=attempt_number,
                      attempt_origin_ns=attempt_origin_ns, **payload)
    event_callback("campaign_attempt_started", benchmark=args.benchmark,
                   graphs=[r.name for r in records], seed_ids=seed_ids,
                   backend="cuda", rounding_workers=args.threads, threads=args.threads)
    monitor = ResourceMonitor(interval_seconds=args.monitor_interval_seconds).start()
    manifest["status"] = "running"
    _write_manifest(manifest_path, manifest)
    try:
        for item in manifest["graphs"]:
            graph_root = run_dir / item["directory"]
            rec = item["record"]
            try:
                graph, raw_sha = load_graph_from_record(rec)
                # A target is trusted only when the graph record explicitly carries
                # a certificate digest and certified-optimum classification.
                certified = None
                if (rec.get("reference_status") == "certified_optimum"
                        and rec.get("certified_optimum") is not None
                        and rec.get("certificate_sha256")):
                    certified = float(rec["certified_optimum"])
                coverage = run_graph(
                    graph, graph_root, int(rec["dataset_id"]), int(rec["graph_id"]),
                    len(seed_ids), eva_config, rounding_config,
                    master=args.master_seed, resume=args.resume,
                    benchmark=args.benchmark, seed_ids=seed_ids,
                    graph_name=rec["name"], raw_sha256=raw_sha,
                    source_url=rec.get("source_url"), source_format=rec.get("format"),
                    expected_vertices=rec.get("expected_n"), expected_edges=rec.get("expected_m"),
                    reference_cut=rec.get("reference_cut"),
                    reference_status=rec.get("reference_status", "unverified"),
                    reference_basis=rec.get("reference_basis"),
                    reference_source_url=rec.get("reference_source_url"),
                    reference_table=rec.get("reference_table"),
                    stop_on_reference_optimum=bool(rec.get("stop_on_reference_optimum", False)),
                    reference_tolerance=float(rec.get("reference_tolerance", 1e-6)),
                    reference_registry_path=rec.get("reference_registry_path"),
                    reference_registry_sha256=rec.get("reference_registry_sha256"),
                    certified_optimum=certified, certificate_sha256=rec.get("certificate_sha256"),
                    protocol_sha256=protocol_sha, hardware_fingerprint=hardware_fp,
                    event_callback=event_callback,
                )
                item["status"] = coverage["status"]
                item["coverage"] = coverage
                if (graph_root / "failure.json").exists():
                    (graph_root / "failure.json").unlink()
            except Exception as exc:
                graph_root.mkdir(parents=True, exist_ok=True)
                failure = {"graph": rec["name"], "error_type": type(exc).__name__,
                           "error": str(exc), "traceback": traceback.format_exc(),
                           "captured_at_utc": datetime.now(timezone.utc).isoformat()}
                event_callback("graph_failed", graph=rec["name"],
                               error_type=type(exc).__name__, error=str(exc))
                atomic_json(graph_root / "failure.json", failure)
                print(failure["traceback"], file=sys.stderr, flush=True)
                item["status"] = "failed"
                item["failure"] = failure
            _write_manifest(manifest_path, manifest)
    except BaseException as exc:
        execution_metadata["status"] = "interrupted_or_exception"
        execution_metadata["error_type"] = type(exc).__name__
        execution_metadata["error"] = str(exc)
        raise
    else:
        execution_metadata["status"] = "finished"
    finally:
        execution_metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        event_callback("campaign_attempt_finished", status=execution_metadata.get("status"),
                       elapsed_seconds=(time.perf_counter_ns() - attempt_origin_ns) / 1e9)
        resources = monitor.stop()
        atomic_json(run_dir / f"resource_usage-attempt{attempt_number:03d}.json", resources)
        prior_resources = json.loads((run_dir / "resource_usage.json").read_text(encoding="utf-8")) if (run_dir / "resource_usage.json").exists() else {}
        available_values = [v for v in (prior_resources.get("minimum_system_available_bytes"), resources.get("minimum_system_available_bytes")) if v is not None]
        vram_values = [v for v in (prior_resources.get("peak_observed_nvidia_vram_bytes_all_devices"), resources.get("peak_observed_nvidia_vram_bytes_all_devices")) if v is not None]
        gpu_util_values = [v for v in (prior_resources.get("peak_observed_gpu_utilization_percent"), resources.get("peak_observed_gpu_utilization_percent")) if v is not None]
        prior_gpu_samples = int(prior_resources.get("gpu_utilization_samples", 0))
        current_gpu_samples = int(resources.get("gpu_utilization_samples", 0))
        total_gpu_samples = prior_gpu_samples + current_gpu_samples
        weighted_gpu_util = (
            float(prior_resources.get("mean_observed_gpu_utilization_percent") or 0.0) * prior_gpu_samples
            + float(resources.get("mean_observed_gpu_utilization_percent") or 0.0) * current_gpu_samples
        )
        aggregate = {
            "attempts": attempt_number,
            "samples": int(prior_resources.get("samples", 0)) + int(resources.get("samples", 0)),
            "peak_process_rss_bytes": max(int(prior_resources.get("peak_process_rss_bytes", 0)), int(resources.get("peak_process_rss_bytes", 0))),
            "minimum_system_available_bytes": min(available_values) if available_values else None,
            "peak_process_cpu_percent": max(float(prior_resources.get("peak_process_cpu_percent", 0.0)), float(resources.get("peak_process_cpu_percent", 0.0))),
            "peak_observed_nvidia_vram_bytes_all_devices": max(vram_values) if vram_values else None,
            "peak_observed_gpu_utilization_percent": max(gpu_util_values) if gpu_util_values else None,
            "mean_observed_gpu_utilization_percent": weighted_gpu_util / total_gpu_samples if total_gpu_samples else None,
            "gpu_utilization_samples": total_gpu_samples,
            "sampling_errors": list(prior_resources.get("sampling_errors", [])) + list(resources.get("sampling_errors", [])),
            "note": resources.get("note"),
        }
        atomic_json(run_dir / "resource_usage.json", aggregate)
        final_hardware = collect_hardware()
        atomic_json(run_dir / f"hardware_final-attempt{attempt_number:03d}.json", final_hardware)
        atomic_json(run_dir / "hardware_final.json", final_hardware)
        attempts[-1] = execution_metadata.copy()
        atomic_json(run_dir / f"execution-attempt{attempt_number:03d}.json", execution_metadata)
        atomic_json(run_dir / "execution.json", {"attempts": attempts})
        _write_manifest(manifest_path, manifest)

    all_complete = all(item.get("status") == "complete" for item in manifest["graphs"])
    manifest["status"] = "complete" if all_complete else "partial"
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_manifest(manifest_path, manifest)

    # Finalize the event log before building the immutable inventory. This is
    # especially important on resume, where a prior artifact manifest exists
    # but becomes stale as soon as new events/resources are appended.
    event_callback("campaign_execution_finished", status=manifest["status"])

    event_path = run_dir / "events.jsonl"
    if event_path.exists():
        (run_dir / "events.jsonl.sha256").write_text(sha256(event_path) + "  events.jsonl\n", encoding="ascii")
    build_artifact_manifest(run_dir)
    manifest["artifact_manifest_sha256"] = sha256(run_dir / "artifact_manifest.json")
    _write_manifest(manifest_path, manifest)
    verification = verify_campaign(run_dir)
    manifest["verification_status"] = verification["status"]
    if verification["status"] != "passed":
        manifest["status"] = "verification_failed"
    _write_manifest(manifest_path, manifest)
    build_report(run_dir)
    return {"run_dir": str(run_dir), "status": manifest["status"],
            "verification": verification["status"], "graphs": len(records),
            "trajectories_expected": len(records) * len(seed_ids) * len(METHODS)}



def load_graph_from_record(record):
    from ..benchmarks.registry import GraphRecord, load_graph
    return load_graph(GraphRecord(**record))
