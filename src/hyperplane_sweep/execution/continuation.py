"""Extend completed G-Set trajectories in place, with no duplicate trace storage.

The existing runner consumes its normal checkpoint state; receipt.json holds
only the compact state not already in trajectory.npz. A graph revision is
staged outside the checkout and published with compare-and-swap semantics.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits
from numba import set_num_threads

from ..benchmarks.identity import source_fingerprint
from ..benchmarks.persistence import atomic_json, atomic_npz, sha256
from ..benchmarks.registry import ROOT, load_graph, resolve_graphs
from ..benchmarks.reporting import build_report
from ..benchmarks.verification import verify_graph
from ..eva import EVAConfig, solve_eva
from ..eva.backend_selection import require_physical_cuda
from ..objective import cut_weight
from ..provenance import collect_environment, collect_hardware
from ..random_streams import FACTOR, PROPOSAL, FALLBACK, rng
from ..rounding import METHODS, RoundingConfig, run_rounding
from ..rounding.runner import TRACE_KEYS
from .campaign import (_protocol_document, _stable_hardware_fingerprint,
                       _stable_environment_fingerprint, _validate_cpu_workers)
from .preflight import _expose_standard_nvidia_smi_path
from .publishing import (GitHubPublisher, build_graph_bundle, gset_integration_paths,
                         graph_slug, make_graph_identity)
from .worker import _git_source_state

LEGACY_SOURCE = "a2def2dfbb636e770149a93986bef0c8ef4f2feb"
SCIENTIFIC_TRACE_KEYS = tuple(k for k in TRACE_KEYS if
    k not in {"wall_ns", "cpu_ns", "iteration_wall_ns", "iteration_cpu_ns",
              "round_wall_ns", "round_cpu_ns", "stagnation_wall_ns", "rss_bytes"})


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def _array(value):
    a = np.asarray(value)
    return np.char.decode(a, "ascii") if a.dtype.kind == "S" else a


def _read_trajectory(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: _array(z[key]) for key in z.files}


def _same_prefix(old, new, keys):
    for key in keys:
        left, right = _array(old[key]), _array(new[key])
        if len(right) < len(left) or not np.array_equal(left, right[:len(left)]):
            raise ValueError(f"Continuation/reconstruction changed the recorded prefix: {key}")


def restore_terminal_state(receipt, arrays, graph, factor):
    """Rebuild the ordinary runner resume state without a duplicate trace."""
    t = receipt["terminal_state"]
    if t.get("schema_version") != 1:
        raise ValueError("Unsupported terminal-state schema")
    rounds = int(receipt["rounds"])
    if rounds != int(arrays["round"][-1]):
        raise ValueError("Terminal iteration mismatch")
    x = np.unpackbits(arrays["best_partition"])[:graph.n].copy()
    if len(x) != graph.n or cut_weight(graph, x) != receipt["best_cut"]:
        raise ValueError("Terminal incumbent score mismatch")
    r = np.asarray(t["r"], dtype=np.float64)
    if r.shape != (factor.shape[1],) or not np.isfinite(r).all():
        raise ValueError("Terminal hyperplane shape/value mismatch")
    current = x.copy()
    if receipt["method"] == "kmeans_nm":
        packed = np.frombuffer(bytes.fromhex(t["current_packed_hex"]), dtype=np.uint8)
        if len(packed) != (graph.n + 7) // 8:
            raise ValueError("Terminal Lloyd labels length mismatch")
        current = np.unpackbits(packed)[:graph.n].copy()
    if bool(t["improved"]) != bool(arrays["improved"][-1]):
        raise ValueError("Terminal improvement flag mismatch")
    state = {
        "r": r, "x": x, "current": current, "best": float(receipt["best_cut"]),
        "initial_cut": float(receipt["initial_cut"]),
        "traces": {k: _array(arrays[k]).tolist() for k in TRACE_KEYS},
        "rounds": rounds, "directions": int(receipt["directions"]),
        "assignments": int(receipt["assignments"]),
        "intervals": int(receipt["candidate_intervals"]),
        "invalid": int(receipt["invalid_candidates"]),
        "last_improvement_round": int(receipt["last_improvement_round"]),
        "last_improvement_elapsed_ns": int(receipt["last_improvement_elapsed_ns"]),
        "best_found_round": int(receipt["best_found_round"]),
        "best_found_elapsed_ns": int(receipt["best_found_elapsed_ns"]),
        "improved": bool(t["improved"]),
        "elapsed_wall_ns": int(receipt["algorithm_wall_ns"]),
        "elapsed_cpu_ns": int(receipt["algorithm_cpu_ns"]),
        "first_started_at_utc": receipt["first_started_at_utc"],
        "resume_count": int(receipt.get("resume_count", 0)),
        "warmup_wall_ns": int(receipt["warmup_wall_ns"]),
        "warmup_cpu_ns": int(receipt["warmup_cpu_ns"]),
        "checkpoint_wall_ns": int(receipt["checkpoint_io_wall_ns"]),
        "proposal_rng_state": t["proposal_rng_state"],
        "fallback_rng_state": t["fallback_rng_state"],
        # Explicit budget extension, not crash recovery. Reopen only eligible
        # trajectories; callers never pass converged/unchanged stops here.
        "stop_reason": "", "stable_labels_at_stop": False,
        "stop_elapsed_wall_ns": None, "stop_elapsed_cpu_ns": None,
        "stop_detected_at_utc": None,
    }
    return state


def extend_trajectory(graph, factor, normal, receipt, arrays, proposal, fallback,
                      config, *, reconstruct_legacy=False):
    """Return (arrays, receipt, additional_iterations, reconstructed).

    No computation of the existing prefix is performed when terminal state is
    available. Old releases omitted state: an explicitly requested, exact
    numerical replay can recover it once, without replacing historical timings.
    """
    receipt = dict(receipt)
    old = RoundingConfig(**receipt["stopping_policy"])
    if old.regime != "patience" or config.regime != "patience":
        raise ValueError("Only iteration-based G-Set trajectories can be extended")
    if (config.max_rounds < old.max_rounds or config.iteration_patience < old.iteration_patience
            or config.gw_patience_enabled):
        raise ValueError("Budgets must not decrease; GW patience must be disabled")
    allowed = {"max_rounds", "iteration_patience", "gw_patience_enabled"}
    if any(v != asdict(config)[k] for k, v in asdict(old).items() if k not in allowed):
        raise ValueError("Continuation may change only budgets and GW patience")
    method, rounds = receipt["method"], int(receipt["rounds"])
    reconstructed = False
    if "terminal_state" not in receipt:
        if not reconstruct_legacy:
            raise ValueError("Legacy result has no terminal state; explicitly request --reconstruct-legacy")
        replay_config = replace(old, max_rounds=max(1, rounds),
                                iteration_patience=rounds + 1, gw_patience_enabled=False)
        if rounds == 0:
            raise ValueError("Zero-iteration legacy result requires manual review")
        replay_trace, replay_x, replay_rec = run_rounding(
            graph, factor, method, normal, proposal, fallback, replay_config)
        if int(replay_rec["rounds"]) != rounds:
            raise ValueError("Legacy replay stopped at a different iteration")
        _same_prefix(arrays, replay_trace, SCIENTIFIC_TRACE_KEYS)
        if not np.array_equal(np.packbits(replay_x), arrays["best_partition"]):
            raise ValueError("Legacy replay did not reproduce the saved partition")
        receipt["terminal_state"] = replay_rec["terminal_state"]
        reconstructed = True

    # Validate saved state even if this trajectory is already finished.
    state = restore_terminal_state(receipt, arrays, graph, factor)
    stagnation = rounds - int(receipt["last_improvement_round"])
    reopen = (receipt["stop_reason"] in ("iteration_limit", "iteration_patience")
              and rounds < config.max_rounds
              and (method == "gw" or stagnation < config.iteration_patience))
    if not reopen:
        if receipt["stop_reason"] == "iteration_patience" and rounds >= config.max_rounds:
            # A previously patience-stopped trajectory exactly at the cap.
            receipt["stop_reason"] = "iteration_limit"
        receipt["stopping_policy"] = asdict(config)
        receipt["iteration_patience"] = None if method == "gw" else config.iteration_patience
        return arrays, receipt, 0, reconstructed

    trace, x, summary = run_rounding(graph, factor, method, normal, proposal, fallback,
                                     config, resume_state=state)
    _same_prefix(arrays, trace, TRACE_KEYS)
    if summary["rounds"] <= rounds or summary["best_cut"] < receipt["best_cut"]:
        raise ArithmeticError("Continuation failed to advance or degraded incumbent")
    updated = {**receipt, **summary}
    reference = updated.get("reference_cut")
    updated["reference_quality_percent"] = (100.0 * updated["best_cut"] / reference
                                             if reference not in (None, 0) else None)
    return {**trace, "best_partition": np.packbits(x)}, updated, summary["rounds"] - rounds, reconstructed


def _runtime_key(environment):
    # Protocol bytes intentionally change on the one-time v8 -> v9 migration.
    return {k: environment.get(k) for k in (
        "platform", "all_installed_distributions", "pip_freeze_sha256",
        "conda_explicit_lock_sha256", "runtime")} | {
        "python_version": (environment.get("python") or {}).get("version"),
        "project_files": {k: v for k, v in environment.get("project_file_sha256", {}).items()
                          if k != "configs/protocol.yaml"}}


@contextmanager
def _staging_directory(root, graph_name):
    """Retain failed staging outside Git; clean successful transient copies."""
    stage = Path(tempfile.mkdtemp(prefix=f"extend-{graph_name}-", dir=root))
    try:
        yield stage
    except BaseException:
        print(f"Extension staging preserved for inspection: {stage}", flush=True)
        raise
    else:
        shutil.rmtree(stage)


def extend_gset_graph(args):
    """Fetch, verify, extend, rebuild and atomically revise one graph on main."""
    records = resolve_graphs("gset", args.graph)
    if len(records) != 1:
        raise ValueError("Select one graph per continuation command")
    record = records[0]
    receipt_path, target = gset_integration_paths("gset", "experiment007", record.name)
    protocol, protocol_raw = _protocol_document()
    if protocol["protocol_id"] != "hyperplane-sweep-protocol-v10":
        raise ValueError("Continuation requires protocol v10")
    source = _git_source_state(ROOT)
    if not source["commit"] or source["working_tree_clean"] is not True:
        raise ValueError("Use the clean, pinned source checkout")
    publisher = GitHubPublisher(ROOT, remote=args.remote, branch=args.branch, base_branch=args.branch)
    parent_ref = publisher._fetch_ref(args.branch)
    parent = publisher._git("rev-parse", parent_ref).stdout.decode().strip()
    old_campaign = publisher.get_remote_json(receipt_path, ref=parent)
    if not old_campaign:
        raise FileNotFoundError(f"No existing graph receipt: {receipt_path}")
    old_digest = _digest({k: v for k, v in old_campaign.items()
                          if k not in ("created_at_utc", "campaign_identity_sha256")})
    if old_digest != old_campaign.get("campaign_identity_sha256"):
        raise ValueError("Parent campaign receipt checksum mismatch")
    legacy = old_campaign.get("protocol_id") == "hyperplane-sweep-protocol-v8"
    if legacy:
        if not args.reconstruct_legacy or old_campaign.get("source_commit_sha") != LEGACY_SOURCE:
            raise ValueError("v8 migration requires --reconstruct-legacy and the approved historical source")
    elif (old_campaign.get("protocol_id") != protocol["protocol_id"]
          or old_campaign.get("source_commit_sha") != source["commit"]
          or old_campaign.get("source_fingerprint_sha256") != source_fingerprint()):
        raise ValueError("Checkout the exact source commit of the v9 parent before extending")
    if old_campaign.get("seed_ids") != list(range(31)) or old_campaign.get("methods") != list(METHODS):
        raise ValueError("Only the complete 31-seed G-Set trial is supported")
    previous_config = RoundingConfig(**old_campaign["rounding_config"])
    max_iterations = int(args.max_iterations)
    patience = previous_config.iteration_patience if args.patience is None else int(args.patience)
    if max_iterations < previous_config.max_rounds or patience < previous_config.iteration_patience:
        raise ValueError("Cannot decrease iteration or patience budgets")
    if not legacy and max_iterations == previous_config.max_rounds and patience == previous_config.iteration_patience:
        return {"status": "unchanged", "graph": record.name, "parent_commit": parent}
    parent_tree = publisher._git("rev-parse", f"{parent}:{target}").stdout.decode().strip()
    parent_receipt_blob = publisher._git("rev-parse", f"{parent}:{receipt_path}").stdout.decode().strip()

    _validate_cpu_workers(32)
    set_num_threads(32)
    _expose_standard_nvidia_smi_path()
    require_physical_cuda()
    hardware = collect_hardware()
    environment = collect_environment(ROOT, source_fingerprint())
    if hardware.get("clock", {}).get("ntp_sync_status") != "synchronized":
        raise ValueError("Windows time synchronization not confirmed")
    if not environment.get("conda_explicit_lock_sha256"):
        raise ValueError("Missing exact Conda lock")
    if _stable_hardware_fingerprint(hardware) != old_campaign.get("hardware_fingerprint"):
        raise ValueError("Hardware does not match the parent graph's lock")
    graph, raw_sha = load_graph(record)
    started = _utc()
    start_clock = time.perf_counter()
    local_root = Path(args.local_root).resolve()
    local_root.mkdir(parents=True, exist_ok=True)

    with _staging_directory(local_root, record.name) as stage:
        root, marker = publisher.fetch_graph_bundle(
            target, stage / "graph", old_campaign["campaign_identity_sha256"])
        identity = read_json(root / "identity.json")
        if _runtime_key(environment) != _runtime_key(read_json(root / "environment.json")):
            raise ValueError("Exact software environment differs from the parent graph")
        if identity["graph_sha256"] != graph.digest() or marker["raw_graph_sha256"] != raw_sha:
            raise ValueError("Parent graph input identity differs")
        factor_ref = read_json(root / "factor_reference.json")
        factor_path = root / "eva" / "factor.npy"
        factor_recovery = "retained_factor"
        if not factor_path.is_file():
            if not legacy:
                raise ValueError("Retained v9 factor is missing")
            # Try the original worker-local checkpoint before any reconstruction.
            worker = read_json(root / "worker.json")["worker_id"]
            slug = graph_slug(record.graph_id, record.name)
            old_local = local_root / "gset" / "experiment005" / worker / "graphs" / slug / "graphs" / slug
            local_ref = old_local / "factor_reference.json"
            supplied = Path(args.factor_file).resolve() if args.factor_file else None
            if supplied is None and local_ref.is_file():
                supplied = old_local / read_json(local_ref)["path"]
            if supplied is not None and supplied.is_file():
                if sha256(supplied) != factor_ref["sha256"]:
                    raise ValueError("Local EVA factor differs from the published hash")
                shutil.copy2(supplied, factor_path)
                factor_recovery = "original_vm_factor"
            else:
                # This is a one-time explicitly authorized legacy reconstruction;
                # never silently substitute a different embedding.
                recovery_dir = stage / "eva-recovery"
                y, state = solve_eva(graph, rng(identity["master_seed"], identity["dataset_id"],
                                                identity["graph_id"], stream=FACTOR),
                                     EVAConfig(**identity["eva"]), recovery_dir)
                del y
                checkpoint = read_json(recovery_dir / "checkpoint.json")
                candidate = recovery_dir / f"factor-{checkpoint['slot']}.npy"
                if state["stop_reason"] != "converged" or sha256(candidate) != factor_ref["sha256"]:
                    raise ValueError("Legacy EVA reconstruction is not byte-identical; refusing continuation")
                shutil.copy2(candidate, factor_path)
                factor_recovery = "exact_recomputed_legacy_factor"
        if sha256(factor_path) != factor_ref["sha256"]:
            raise ValueError("EVA factor hash mismatch")
        factor_ref["path"] = "eva/factor.npy"
        atomic_json(root / "factor_reference.json", factor_ref)
        factor = np.load(factor_path, allow_pickle=False)
        with threadpool_limits(limits=1):
            previous_verification = verify_graph(root, record.to_dict(), 31, list(range(31)))
            if previous_verification["status"] != "passed":
                raise ValueError(f"Parent graph failed verification: {previous_verification['errors']}")
            new_policy = replace(RoundingConfig(**identity["rounding"]),
                                 max_rounds=max_iterations, iteration_patience=patience,
                                 gw_patience_enabled=False)
            protocol_sha = hashlib.sha256(protocol_raw).hexdigest()
            additional, reconstructed, advanced = 0, 0, 0
            old_graph_identity = marker["graph_identity_sha256"]
            for seed in range(31):
                seed_dir = root / f"seed-{seed:03d}"
                normal = np.load(seed_dir / "initial_normal.npy", allow_pickle=False)
                for method in METHODS:
                    folder = seed_dir / method
                    receipt = read_json(folder / "receipt.json")
                    path = folder / "trajectory.npz"
                    arrays = _read_trajectory(path)
                    proposal = rng(identity["master_seed"], identity["dataset_id"], identity["graph_id"],
                                   seed_id=seed, stream=PROPOSAL, method=method)
                    fallback = rng(identity["master_seed"], identity["dataset_id"], identity["graph_id"],
                                   seed_id=seed, stream=FALLBACK, method=method)
                    updated_arrays, rec, delta, rebuilt = extend_trajectory(
                        graph, factor, normal, receipt, arrays, proposal, fallback, new_policy,
                        reconstruct_legacy=legacy)
                    if delta:
                        atomic_npz(path, **updated_arrays)
                    rec.update({"trajectory_sha256": sha256(path), "source_sha256": source_fingerprint(),
                                "protocol_sha256": protocol_sha})
                    atomic_json(folder / "receipt.json", rec)
                    additional += delta
                    advanced += int(delta > 0)
                    reconstructed += int(rebuilt)
            identity.update({"source_sha256": source_fingerprint(), "protocol_sha256": protocol_sha,
                             "rounding": asdict(new_policy)})
            atomic_json(root / "identity.json", identity)
            verification = verify_graph(root, record.to_dict(), 31, list(range(31)))
            if verification["status"] != "passed":
                raise ValueError(f"Extended graph failed independent verification: {verification['errors']}")
        del factor
        extension = {
            "parent_commit": parent, "parent_graph_identity_sha256": old_graph_identity,
            "parent_campaign_identity_sha256": old_campaign["campaign_identity_sha256"],
            "parent_source_commit_sha": old_campaign["source_commit_sha"],
            "parent_protocol_sha256": old_campaign["protocol_sha256"],
            "previous_max_iterations": previous_config.max_rounds,
            "previous_patience": previous_config.iteration_patience,
            "maximum_iterations": max_iterations, "patience": patience,
            "gw_patience_enabled": False, "additional_iterations": additional,
            "advanced_trajectories": advanced, "legacy_reconstructed_trajectories": reconstructed,
            "factor_recovery": factor_recovery, "started_at_utc": started,
            "finished_at_utc": _utc(), "elapsed_seconds_including_verification": time.perf_counter() - start_clock,
            "note": "Only additional iterations enter existing trajectory clocks. Legacy reconstruction/verification overhead is separate.",
        }
        hardware_final = collect_hardware()
        if _stable_hardware_fingerprint(hardware_final) != old_campaign.get("hardware_fingerprint"):
            raise ValueError("Hardware lock changed during extension")
        if hardware_final.get("clock", {}).get("ntp_sync_status") != "synchronized":
            raise ValueError("Final clock synchronization not confirmed")
        # Retain original run metadata; record the extension separately inside
        # its existing execution receipt. The Git parent holds prior receipts.
        for name in ("dataset_manifest.json", "dataset_registry.csv", "hardware.json",
                     "events.jsonl", "events.jsonl.sha256", "resource_usage.json"):
            if (root / name).is_file():
                shutil.copy2(root / name, stage / name)
        for pattern in ("execution-attempt*.json", "resource_usage-attempt*.json"):
            for p in root.glob(pattern):
                shutil.copy2(p, stage / p.name)
        execution = read_json(root / "execution.json") if (root / "execution.json").is_file() else {}
        execution["extension"] = extension
        atomic_json(stage / "execution.json", execution)
        atomic_json(stage / "hardware_final.json", hardware_final)
        atomic_json(stage / "environment.json", environment)
        (stage / "environment-lock.txt").write_text(environment["pip_freeze"], encoding="utf-8", newline="\n")
        (stage / "conda-explicit-lock.txt").write_text(environment["conda_explicit_lock"], encoding="utf-8", newline="\n")
        (stage / "protocol.yaml").write_bytes(protocol_raw)
        build_report(stage, verification=verification, manifest={
            "run_id": record.name, "graphs": [{"name": record.name, "graph_id": record.graph_id,
                                              "directory": "graph"}],
            "config": {"seed_ids": list(range(31))}})
        campaign = {k: v for k, v in old_campaign.items()
                    if k not in ("created_at_utc", "campaign_identity_sha256")}
        campaign.update({
            "campaign_id": "experiment007", "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol_sha, "source_commit_sha": source["commit"],
            "source_fingerprint_sha256": source_fingerprint(), "source_working_tree_clean": True,
            "rounding_config": asdict(replace(previous_config, max_rounds=max_iterations,
                                             iteration_patience=patience, gw_patience_enabled=False)),
            "hardware_fingerprint": _stable_hardware_fingerprint(hardware),
            "environment_fingerprint": _stable_environment_fingerprint(environment),
            "conda_explicit_lock_sha256": environment["conda_explicit_lock_sha256"],
            "extension": extension,
        })
        campaign["campaign_identity_sha256"] = _digest(campaign)
        campaign["created_at_utc"] = _utc()
        new_graph_identity = make_graph_identity(campaign["campaign_identity_sha256"], "gset",
            record.graph_id, record.name, raw_sha, graph.digest(), protocol_sha,
            list(range(31)), identity["master_seed"], list(METHODS))
        worker = read_json(root / "worker.json")
        bundle = stage / "publish"
        build_graph_bundle(stage, "graph", bundle, campaign_id="experiment007",
                           worker_id=worker["worker_id"], worker_index=worker["worker_index"],
                           worker_count=worker["worker_count"],
                           verification={**verification, "extension": extension},
                           campaign_identity_sha256=campaign["campaign_identity_sha256"],
                           graph_identity_sha256=new_graph_identity,
                           worker_attempt_started_at_utc=worker["worker_attempt_started_at_utc"])
        if args.dry_run:
            return {"status": "verified_not_published", "graph": record.name, **extension}
        return {**publisher.revise_graph_bundle(bundle, target, receipt_path, campaign,
                    parent_commit=parent, parent_tree=parent_tree, parent_receipt_blob=parent_receipt_blob),
                **extension}
