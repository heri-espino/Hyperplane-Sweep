"""Independent verification of graph evidence published on GitHub."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..benchmarks.registry import ROOT, resolve_graphs, load_graph
from ..benchmarks.persistence import atomic_json, sha256
from ..benchmarks.verification import (
    _independent_cut, _independent_factor_objective, _independent_factor_audit,
    _labels_from_factor, _verify_rounding_trace, _replay_one_method,
)
from ..eva import EVAConfig, solve_eva
from ..random_streams import rng, seed_entropy, FACTOR, INITIAL, PROPOSAL, FALLBACK, ORDER
from ..rounding import METHODS
from ..benchmarks.identity import source_fingerprint
from .publishing import GitHubPublisher, graph_result_path, verify_artifact_manifest, make_graph_identity, gset_integration_paths


def _packed_labels(path, n):
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    if len(raw) != (n + 7) // 8:
        raise ValueError(f"Packed partition has {len(raw)} bytes; expected {(n + 7) // 8}")
    return np.unpackbits(raw)[:n]


def verify_published_graph(args):
    if bool(getattr(args, "recompute_eva", False) or getattr(args, "replay", False) or getattr(args, "replay_seeds", None)):
        from ..eva.backend_selection import require_physical_cuda
        require_physical_cuda()
    records = resolve_graphs(args.benchmark, args.graph)
    if len(records) != 1:
        raise ValueError("verify-published requires exactly one graph")
    record = records[0]
    target = graph_result_path(args.benchmark, args.campaign_id, record.graph_id, record.name)
    publisher = GitHubPublisher(ROOT, remote=args.remote, branch=args.branch,
                                base_branch=args.base_branch,
                                allow_non_github_remote=bool(getattr(args, "allow_non_github_remote", False)))
    campaign_path = f"results/{args.benchmark}/{args.campaign_id}/campaign.json"
    if getattr(args, "gset_integration", False):
        campaign_path, target = gset_integration_paths(args.benchmark, args.campaign_id, record.name)
    campaign = publisher.get_remote_json(campaign_path)
    if campaign is None:
        raise FileNotFoundError(f"Published campaign manifest is missing: {campaign_path}")

    local_root = Path(args.local_root)
    local_root.mkdir(parents=True, exist_ok=True)
    bundle_dir = local_root / args.benchmark / args.campaign_id / f"verify-{record.graph_id:03d}"
    bundle_dir, completion = publisher.fetch_graph_bundle(
        target, bundle_dir, campaign.get("campaign_identity_sha256")
    )
    manifest = verify_artifact_manifest(bundle_dir, completion)
    graph, raw_sha = load_graph(record)
    graph_meta = json.loads((bundle_dir / "graph.json").read_text(encoding="utf-8"))
    identity = json.loads((bundle_dir / "identity.json").read_text(encoding="utf-8"))
    factor_ref = json.loads((bundle_dir / "factor_reference.json").read_text(encoding="utf-8"))
    eva_summary = json.loads((bundle_dir / "eva_summary.json").read_text(encoding="utf-8"))
    graph_execution = json.loads((bundle_dir / "graph_execution.json").read_text(encoding="utf-8"))
    worker_meta = json.loads((bundle_dir / "worker.json").read_text(encoding="utf-8"))
    hardware_meta = json.loads((bundle_dir / "hardware.json").read_text(encoding="utf-8"))
    hardware_final_meta = json.loads((bundle_dir / "hardware_final.json").read_text(encoding="utf-8"))
    verification_meta = json.loads((bundle_dir / "verification.json").read_text(encoding="utf-8"))

    errors = []
    checks = ["remote_artifact_manifest", "graph_input_identity"]
    if campaign.get("benchmark") != args.benchmark or completion.get("benchmark") != args.benchmark:
        errors.append("benchmark identity differs between request, campaign and graph completion")
    if completion.get("graph_id") != record.graph_id or completion.get("graph_name") != record.name:
        errors.append("graph ID/name differs between the registry and completion marker")
    selected_records = [item for item in campaign.get("selected_graphs", [])
                        if int(item.get("graph_id", -1)) == int(record.graph_id)]
    if not selected_records or selected_records[0].get("name") != record.name:
        errors.append("graph is not present in the frozen campaign graph selection")
    if raw_sha != graph_meta.get("raw_graph_sha256") or raw_sha != completion.get("raw_graph_sha256"):
        errors.append("local raw graph SHA-256 differs from published graph/completion metadata")
    if graph.digest() != graph_meta.get("canonical_graph_sha256") or graph.digest() != completion.get("canonical_graph_sha256"):
        errors.append("local canonical graph SHA-256 differs from published graph/completion metadata")
    if identity.get("graph_sha256") != graph.digest():
        errors.append("published graph identity does not match the local canonical graph")
    if int(identity.get("master_seed", -1)) != int(campaign.get("master_seed", -2)):
        errors.append("graph master seed differs from the frozen campaign manifest")
    recorded_threads = (hardware_meta.get("cpu") or {}).get("numba_threads_active")
    requested_threads = (identity.get("rounding") or {}).get("workers")
    if recorded_threads is not None and requested_threads is not None and int(recorded_threads) != int(requested_threads):
        errors.append("actual Numba CPU thread count differs from the frozen rounding worker count")
    if identity.get("protocol_sha256") != campaign.get("protocol_sha256"):
        errors.append("graph protocol hash differs from the campaign manifest")
    if identity.get("source_sha256") != campaign.get("source_fingerprint_sha256"):
        errors.append("graph source fingerprint differs from the campaign manifest")
    environment_path = bundle_dir / "environment.json"
    if environment_path.is_file():
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        git_state = environment.get("git") or {}
        if campaign.get("source_commit_sha") and git_state.get("commit") != campaign.get("source_commit_sha"):
            errors.append("graph environment Git commit differs from the campaign's pinned source commit")
        if campaign.get("source_working_tree_clean") is True and git_state.get("working_tree_clean") is not True:
            errors.append("published run was not captured from a clean source working tree")
    if completion.get("verification_status") != "passed":
        errors.append("published completion marker does not claim passed verification")
    campaign_payload = {k: v for k, v in campaign.items()
                        if k not in ("campaign_identity_sha256", "created_at_utc")}
    campaign_digest = hashlib.sha256(json.dumps(campaign_payload, sort_keys=True,
                                                separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    if campaign_digest != campaign.get("campaign_identity_sha256"):
        errors.append("campaign manifest identity checksum is invalid")
    expected_graph_identity = make_graph_identity(
        campaign.get("campaign_identity_sha256"), args.benchmark, record.graph_id, record.name,
        graph_meta.get("raw_graph_sha256"), graph_meta.get("canonical_graph_sha256"),
        campaign.get("protocol_sha256"), completion.get("seed_ids", []),
        int(campaign.get("master_seed", 2026)), list(METHODS))
    if completion.get("graph_identity_sha256") != expected_graph_identity:
        errors.append("graph completion identity checksum is invalid")
    if completion.get("factor_sha256") != factor_ref.get("sha256"):
        errors.append("completion marker and EVA factor receipt hashes differ")
    if factor_ref.get("path"):
        if factor_ref["path"] != "eva/factor.npy" or sha256(bundle_dir / "eva/factor.npy") != factor_ref["sha256"]:
            errors.append("retained EVA factor differs from factor receipt")
    expected_rank = 100 if args.benchmark == "snap_dimacs10" else min(graph.n, int(np.ceil(np.sqrt(2 * (graph.n + 1)))))
    if int(identity.get("eva", {}).get("rank", -1)) != expected_rank:
        errors.append(f"EVA rank differs from protocol-v5: expected {expected_rank}")
    if factor_ref.get("shape") != [graph.n, expected_rank]:
        errors.append("published factor reference shape differs from graph size and prescribed rank")
    if factor_ref.get("dtype") != identity.get("eva", {}).get("dtype"):
        errors.append("published factor reference dtype differs from the EVA configuration")
    if eva_summary.get("trajectory_sha256") != sha256(bundle_dir / "eva" / "trajectory.npz"):
        errors.append("published EVA sweep trace checksum differs from EVA summary")
    if graph_execution.get("graph_started_at_utc") != completion.get("graph_started_at_utc"):
        errors.append("graph start timestamp differs between graph execution receipt and completion marker")
    if graph_execution.get("clock_sync_status_at_start") != completion.get("clock_sync_status_at_start"):
        errors.append("start clock-sync status differs between graph execution receipt and completion marker")
    if graph_execution.get("clock_sync_status_at_finish") != completion.get("clock_sync_status_at_finish"):
        errors.append("finish clock-sync status differs between graph execution receipt and completion marker")
    if graph_execution.get("clock_sync_status_at_start") != (hardware_meta.get("clock") or {}).get("ntp_sync_status", "unknown"):
        errors.append("start clock-sync status differs from hardware inventory")
    if graph_execution.get("clock_sync_status_at_finish") != (hardware_final_meta.get("clock") or {}).get("ntp_sync_status", "unknown"):
        errors.append("finish clock-sync status differs from final hardware inventory")
    if graph_execution.get("worker_attempt_started_at_utc") != completion.get("worker_attempt_started_at_utc"):
        errors.append("worker-attempt start timestamp differs between graph execution receipt and completion marker")
    if graph_execution.get("graph_finished_at_utc") != completion.get("graph_finished_at_utc"):
        errors.append("graph finish timestamp differs between graph execution receipt and completion marker")
    if completion.get("completed_at_utc") and completion.get("graph_finished_at_utc"):
        from datetime import datetime
        if datetime.fromisoformat(completion["completed_at_utc"]) < datetime.fromisoformat(completion["graph_finished_at_utc"]):
            errors.append("graph publication completion timestamp precedes graph execution finish")
    if graph_execution.get("graph_calendar_elapsed_seconds_including_resume_downtime") != completion.get("graph_calendar_elapsed_seconds_including_resume_downtime"):
        errors.append("graph calendar duration differs between graph execution receipt and completion marker")
    if int(graph_execution.get("total_algorithm_wall_ns_sum_of_serial_phases", -1)) != int(completion.get("total_algorithm_wall_ns_sum_of_serial_phases", -2)):
        errors.append("graph algorithm wall-time aggregate differs from completion marker")
    if int(graph_execution.get("total_active_wall_ns_excluding_resume_downtime", -1)) != int(completion.get("total_active_wall_ns_excluding_resume_downtime", -2)):
        errors.append("graph active wall-time aggregate differs from completion marker")
    if int(graph_execution.get("rounding_trajectory_count", -1)) != len(completion.get("seed_ids", [])) * len(METHODS):
        errors.append("graph execution receipt has incomplete trajectory timing coverage")
    publication_transforms = verification_meta.get("publication_transforms") or {}
    transform_rows = publication_transforms.get("trajectories", [])
    if int(publication_transforms.get("trajectory_count", -1)) != len(completion.get("seed_ids", [])) * len(METHODS):
        errors.append("publication encoding receipt has incomplete trajectory coverage")
    transform_map = {(int(x.get("seed_id", -1)), x.get("method")): x for x in transform_rows}

    seed_ids = [int(x) for x in completion.get("seed_ids", [])]
    if seed_ids != [int(x) for x in campaign.get("seed_ids", [])]:
        errors.append("published seed IDs differ from the campaign manifest")
    if completion.get("methods") != list(METHODS) or campaign.get("methods") != list(METHODS):
        errors.append("published/campaign method list differs from the canonical six-method list")

    trajectory_count = 0
    replayed_count = 0
    observed_rounding_wall_ns = 0
    observed_rounding_cpu_ns = 0
    observed_rounding_active_wall_ns = 0
    observed_rounding_checkpoint_io_ns = 0
    observed_rounding_warmup_wall_ns = 0
    observed_rounding_calendar_seconds = 0.0
    observed_lifecycle_starts = [eva_summary.get("first_started_at_utc"), worker_meta.get("worker_attempt_started_at_utc")]
    observed_lifecycle_finishes = [eva_summary.get("finished_at_utc")]
    replay_selection = set(seed_ids if args.replay else [])
    if args.replay_seeds:
        replay_selection = {int(x.strip()) for x in args.replay_seeds.split(",") if x.strip()}
        if not replay_selection.issubset(set(seed_ids)):
            raise ValueError("--replay-seeds must be a subset of the published seed IDs")
        if replay_selection and not args.recompute_eva and not args.replay:
            raise ValueError("--replay-seeds requires --recompute-eva or --replay")
    do_recompute = bool(args.recompute_eva or args.replay or args.replay_seeds)

    factor = None
    eva_recomputation = None
    projection_matches = []
    exact_factor = False
    if do_recompute:
        current_source_sha = source_fingerprint()
        try:
            current_git_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                         text=True, stderr=subprocess.DEVNULL).strip()
            current_git_dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"],
                                                             text=True, stderr=subprocess.DEVNULL).strip())
        except Exception:
            current_git_commit, current_git_dirty = None, True
        if current_git_commit != campaign.get("source_commit_sha"):
            errors.append("current Git commit differs from the campaign's pinned source commit; checkout the recorded source tag before EVA recomputation")
        if current_git_dirty:
            errors.append("EVA recomputation requires a clean source working tree")
        if current_source_sha != identity.get("source_sha256"):
            errors.append("current source fingerprint differs from the published run; checkout the recorded source before EVA recomputation")
        eva_config_data = dict(identity["eva"])
        eva_config = EVAConfig(**eva_config_data)
        factor_rng = rng(identity["master_seed"], identity["dataset_id"], identity["graph_id"], stream=FACTOR)
        eva_local = local_root / args.benchmark / args.campaign_id / f"eva-recompute-{record.graph_id:03d}"
        if (current_source_sha != identity.get("source_sha256")
                or current_git_commit != campaign.get("source_commit_sha") or current_git_dirty):
            y = None
            recomputed_state = None
        else:
            y, recomputed_state = solve_eva(graph, factor_rng, eva_config, eva_local, resume=False)
        if y is not None:
            checkpoint = json.loads((eva_local / "checkpoint.json").read_text(encoding="utf-8"))
            factor_file = eva_local / f"factor-{checkpoint['slot']}.npy"
            recomputed_factor_sha = sha256(factor_file)
            objective = _independent_factor_objective(graph, y)
            unit_error, stationarity = _independent_factor_audit(graph, y)
            objective_delta = float(objective - float(eva_summary["objective"]))
            relative_objective_delta = abs(objective_delta) / max(1.0, abs(float(eva_summary["objective"])))
            exact_factor = recomputed_factor_sha == factor_ref.get("sha256")
            scientific_trace_keys = ("sweep", "objective", "relative_objective_window",
                                     "max_row_angle", "unit_norm_error",
                                     "stationarity_angle", "audit_performed")
            recomputed_trace = recomputed_state.get("trace", {})
            trace_differences = {}
            with np.load(bundle_dir / "eva" / "trajectory.npz", allow_pickle=False) as published_trace:
                for key in scientific_trace_keys:
                    if key not in published_trace.files or key not in recomputed_trace:
                        errors.append(f"recomputed EVA trace is missing scientific field {key}")
                        continue
                    left = np.asarray(published_trace[key])
                    raw_right = recomputed_trace[key]
                    if any(value is None for value in raw_right):
                        right = np.asarray([np.nan if value is None else value for value in raw_right], dtype=np.float64)
                    else:
                        right = np.asarray(raw_right)
                    if left.shape != right.shape:
                        errors.append(f"recomputed EVA trace shape differs for {key}")
                        continue
                    if left.dtype.kind in "biu" and right.dtype.kind in "biu":
                        equal = np.array_equal(left, right)
                        difference = 0.0 if equal else float("inf")
                    else:
                        equal = np.allclose(left, right, rtol=1e-7, atol=1e-9, equal_nan=True)
                        finite = np.isfinite(left) & np.isfinite(right)
                        difference = (float(np.max(np.abs(left[finite] - right[finite]) / np.maximum(1.0, np.abs(left[finite]))))
                                      if np.any(finite) else 0.0)
                    trace_differences[key] = {"allclose": bool(equal), "max_relative_difference": difference}
                    if exact_factor and not equal:
                        errors.append(f"recomputed EVA scientific trace differs for {key} despite exact factor match")
            eva_recomputation = {
                "status": "exact_factor_match" if exact_factor else (
                    "numerically_consistent" if relative_objective_delta <= 1e-5 else "diverged"),
                "published_factor_sha256": factor_ref.get("sha256"),
                "recomputed_factor_sha256": recomputed_factor_sha,
                "exact_factor_match": exact_factor,
                "scientific_trace_comparison": trace_differences,
                "published_objective": float(eva_summary["objective"]),
                "recomputed_objective": float(objective),
                "relative_objective_difference": relative_objective_delta,
                "recomputed_unit_norm_error": unit_error,
                "recomputed_stationarity_angle": stationarity,
                "backend": eva_config.backend,
                "sweeps": recomputed_state.get("sweep"),
            }
            if relative_objective_delta > 1e-5:
                errors.append("recomputed EVA objective differs from the published objective by more than 1e-5 relative")
            if recomputed_state.get("stop_reason") != "converged":
                errors.append(f"recomputed EVA did not converge: {recomputed_state.get('stop_reason')}")
            checks.append("independent_eva_recomputation")
            factor = y
        else:
            eva_recomputation = {"status": "not_run_source_mismatch", "source_fingerprint_matches": False}

    for seed_id in seed_ids:
        seed_dir = bundle_dir / f"seed-{seed_id:03d}"
        seed_meta_path = seed_dir / "seed.json"
        normal_path = seed_dir / "initial_normal.npy"
        initial_partition_path = seed_dir / "initial_partition.bin"
        if not all(path.is_file() for path in (seed_meta_path, normal_path, initial_partition_path)):
            errors.append(f"seed {seed_id}: seed metadata or paired initialization artifacts are missing")
            continue
        seed_meta = json.loads(seed_meta_path.read_text(encoding="utf-8"))
        normal = np.load(normal_path, allow_pickle=False)
        expected_seed_identity = {
            "master_seed": int(identity["master_seed"]),
            "dataset_id": int(identity["dataset_id"]),
            "graph_id": int(identity["graph_id"]),
            "factor_start": 0, "seed_id": int(seed_id),
            "initial_stream": INITIAL, "proposal_stream": PROPOSAL,
            "fallback_stream": FALLBACK, "order_stream": 4,
            "algorithm": "PCG64",
            "initial_entropy": seed_entropy(identity["master_seed"], identity["dataset_id"], identity["graph_id"], 0, seed_id, INITIAL),
        }
        if seed_meta.get("seed_identity") != expected_seed_identity:
            errors.append(f"seed {seed_id}: RNG identity differs from the documented derivation")
        regenerated_normal = rng(identity["master_seed"], identity["dataset_id"], identity["graph_id"],
                                 seed_id=seed_id, stream=INITIAL).standard_normal(len(normal))
        regenerated_normal /= np.linalg.norm(regenerated_normal)
        normal_hash = hashlib.sha256(np.asarray(normal, dtype="<f8").tobytes()).hexdigest()
        if not np.array_equal(normal, regenerated_normal):
            errors.append(f"seed {seed_id}: initial normal does not reproduce from PCG64")
        if normal_hash != seed_meta.get("initial_normal_sha256"):
            errors.append(f"seed {seed_id}: initial normal SHA-256 mismatch")
        initial_labels = _packed_labels(initial_partition_path, graph.n)
        initial_hash = hashlib.sha256(np.packbits(initial_labels).tobytes()).hexdigest()
        initial_score = _independent_cut(graph, initial_labels)
        if initial_hash != seed_meta.get("initial_partition_sha256"):
            errors.append(f"seed {seed_id}: initial partition SHA-256 mismatch")
        if not np.isclose(initial_score, seed_meta.get("initial_cut", np.nan), rtol=1e-12, atol=1e-8):
            errors.append(f"seed {seed_id}: initial partition cut differs from its receipt")
        if do_recompute and factor is not None:
            regenerated_initial = _labels_from_factor(factor, normal)
            projection_match = bool(np.array_equal(regenerated_initial, initial_labels))
            projection_matches.append(projection_match)
            if not projection_match and (exact_factor or args.replay):
                errors.append(f"seed {seed_id}: recomputed EVA factor does not reproduce the published initial partition")

        order = seed_meta.get("method_execution_order", [])
        if len(order) != len(METHODS) or set(order) != set(METHODS):
            errors.append(f"seed {seed_id}: method execution order is incomplete")
        for method in METHODS:
            method_dir = seed_dir / method
            receipt_path = method_dir / "receipt.json"
            trajectory_path = method_dir / "trajectory.npz"
            prefix = f"seed {seed_id} method {method}"
            if not receipt_path.is_file() or not trajectory_path.is_file():
                errors.append(f"{prefix}: receipt or trajectory is missing")
                continue
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if sha256(trajectory_path) != receipt.get("trajectory_sha256"):
                errors.append(f"{prefix}: trajectory SHA-256 differs from its receipt")
            if receipt.get("factor_sha256") != factor_ref.get("sha256"):
                errors.append(f"{prefix}: factor SHA-256 differs from graph EVA receipt")
            if receipt.get("initial_normal_sha256") != normal_hash:
                errors.append(f"{prefix}: paired initial normal hash mismatch")
            if receipt.get("initial_partition_sha256") != initial_hash:
                errors.append(f"{prefix}: paired initial partition hash mismatch")
            if receipt.get("graph_sha256") != graph.digest():
                errors.append(f"{prefix}: canonical graph identity mismatch")
            expected_method_rng = {
                "method": method,
                "proposal_entropy": seed_entropy(identity["master_seed"], identity["dataset_id"], identity["graph_id"], 0, seed_id, PROPOSAL, method),
                "fallback_entropy": seed_entropy(identity["master_seed"], identity["dataset_id"], identity["graph_id"], 0, seed_id, FALLBACK, method),
            }
            if receipt.get("method_rng_identity") != expected_method_rng:
                errors.append(f"{prefix}: method-specific RNG identity mismatch")
            if receipt.get("stopping_policy") != identity.get("rounding"):
                errors.append(f"{prefix}: stopping policy differs from graph identity")
            transform = transform_map.get((int(seed_id), method))
            if not transform:
                errors.append(f"{prefix}: publication encoding receipt is missing")
            else:
                if transform.get("local_trajectory_sha256") != receipt.get("local_trajectory_sha256"):
                    errors.append(f"{prefix}: local trajectory hash in publication receipt differs")
                if transform.get("published_trajectory_sha256") != receipt.get("trajectory_sha256"):
                    errors.append(f"{prefix}: published trajectory hash in publication receipt differs")
                if transform.get("encoding") != receipt.get("published_hash_encoding"):
                    errors.append(f"{prefix}: trajectory encoding differs between receipt and verification metadata")
            observed_rounding_wall_ns += int(receipt.get("algorithm_wall_ns", 0))
            observed_rounding_cpu_ns += int(receipt.get("algorithm_cpu_ns", 0))
            observed_rounding_active_wall_ns += int(receipt.get("active_wall_ns_excluding_resume_downtime", 0))
            observed_rounding_checkpoint_io_ns += int(receipt.get("checkpoint_io_wall_ns", 0))
            observed_rounding_warmup_wall_ns += int(receipt.get("warmup_wall_ns", 0))
            observed_rounding_calendar_seconds += float(receipt.get("calendar_elapsed_seconds", 0.0))
            observed_lifecycle_starts.append(receipt.get("first_started_at_utc"))
            observed_lifecycle_finishes.append(receipt.get("finished_at_utc"))
            with np.load(trajectory_path, allow_pickle=False) as arrays:
                if "best_partition" not in arrays.files:
                    errors.append(f"{prefix}: published final partition is missing")
                    continue
                labels = np.unpackbits(arrays["best_partition"])[:graph.n]
                score = _independent_cut(graph, labels)
                if not np.isclose(score, receipt.get("best_cut", np.nan), rtol=1e-12, atol=1e-8):
                    errors.append(f"{prefix}: independently recomputed cut differs from the receipt")
                _verify_rounding_trace(arrays, receipt, graph, labels, errors, prefix)
            if seed_id in replay_selection and factor is not None:
                replay_receipt = dict(receipt)
                replay_receipt["_trajectory_path"] = str(trajectory_path)
                if _replay_one_method(graph, factor, normal, method, replay_receipt,
                                      identity, seed_id, errors):
                    replayed_count += 1
            trajectory_count += 1

    expected = len(seed_ids) * len(METHODS)
    if trajectory_count != expected:
        errors.append(f"published trajectory coverage mismatch: {trajectory_count}/{expected}")
    if observed_rounding_wall_ns != int(graph_execution.get("rounding_algorithm_wall_ns", -1)):
        errors.append("sum of rounding algorithm wall times differs from graph execution receipt")
    if observed_rounding_cpu_ns != int(graph_execution.get("rounding_algorithm_cpu_ns", -1)):
        errors.append("sum of rounding algorithm CPU times differs from graph execution receipt")
    if observed_rounding_active_wall_ns != int(graph_execution.get("rounding_active_wall_ns_excluding_resume_downtime", -1)):
        errors.append("sum of rounding active wall times differs from graph execution receipt")
    if observed_rounding_checkpoint_io_ns != int(graph_execution.get("rounding_checkpoint_io_wall_ns", -1)):
        errors.append("sum of rounding checkpoint I/O times differs from graph execution receipt")
    if observed_rounding_warmup_wall_ns != int(graph_execution.get("rounding_warmup_wall_ns", -1)):
        errors.append("sum of rounding warm-up times differs from graph execution receipt")
    if not np.isclose(observed_rounding_calendar_seconds, float(graph_execution.get("sum_of_individual_rounding_calendar_seconds", -1)), rtol=1e-10, atol=1e-6):
        errors.append("sum of individual rounding calendar durations differs from graph execution receipt")
    eva_wall = int(eva_summary.get("algorithm_wall_ns", 0))
    eva_cpu = int(eva_summary.get("algorithm_cpu_ns", 0))
    if eva_wall != int(graph_execution.get("eva_algorithm_wall_ns", -1)):
        errors.append("EVA algorithm wall time differs from graph execution receipt")
    if eva_cpu != int(graph_execution.get("eva_algorithm_cpu_ns", -1)):
        errors.append("EVA algorithm CPU time differs from graph execution receipt")
    if int(eva_summary.get("setup_wall_ns_total", 0)) != int(graph_execution.get("eva_setup_wall_ns", -1)):
        errors.append("EVA setup wall time differs from graph execution receipt")
    if int(eva_summary.get("checkpoint_io_wall_ns", 0)) != int(graph_execution.get("eva_checkpoint_io_wall_ns", -1)):
        errors.append("EVA checkpoint I/O time differs from graph execution receipt")
    if eva_wall + observed_rounding_wall_ns != int(graph_execution.get("total_algorithm_wall_ns_sum_of_serial_phases", -1)):
        errors.append("sum of EVA and rounding algorithm wall times differs from graph execution receipt")
    if eva_cpu + observed_rounding_cpu_ns != int(graph_execution.get("total_algorithm_cpu_ns_sum_of_serial_phases", -1)):
        errors.append("sum of EVA and rounding algorithm CPU times differs from graph execution receipt")
    expected_active_wall = (eva_wall + int(eva_summary.get("setup_wall_ns_total", 0))
                            + int(eva_summary.get("checkpoint_io_wall_ns", 0))
                            + observed_rounding_active_wall_ns
                            + observed_rounding_checkpoint_io_ns
                            + observed_rounding_warmup_wall_ns)
    if expected_active_wall != int(graph_execution.get("total_active_wall_ns_excluding_resume_downtime", -1)):
        errors.append("sum of EVA/rounding active wall time differs from graph execution receipt")
    valid_starts = [x for x in observed_lifecycle_starts if x]
    valid_finishes = [x for x in observed_lifecycle_finishes if x]
    if valid_starts and min(valid_starts) != graph_execution.get("graph_started_at_utc"):
        errors.append("graph start time is not the earliest worker/EVA/rounding start")
    if valid_finishes and max(valid_finishes) != graph_execution.get("graph_finished_at_utc"):
        errors.append("graph finish time is not the latest EVA/rounding finish")
    if graph_execution.get("graph_started_at_utc") and graph_execution.get("graph_finished_at_utc"):
        from datetime import datetime
        elapsed = (datetime.fromisoformat(graph_execution["graph_finished_at_utc"])
                   - datetime.fromisoformat(graph_execution["graph_started_at_utc"])).total_seconds()
        recorded = float(graph_execution.get("graph_calendar_elapsed_seconds_including_resume_downtime", -1))
        if not np.isclose(elapsed, recorded, rtol=1e-10, atol=1e-6):
            errors.append("graph calendar elapsed time does not match its start/finish timestamps")
    checks.extend(["seed_reconstruction", "paired_initialization_hashes",
                   "independent_cut_recomputation", "iteration_and_stopping_telemetry",
                   "six_method_coverage"])
    if replay_selection:
        checks.append("deterministic_rounding_replay")
    if eva_recomputation is not None and factor is not None:
        eva_recomputation["initial_projection_matches"] = sum(projection_matches)
        eva_recomputation["initial_projection_total"] = len(projection_matches)
        eva_recomputation["initial_projection_exact"] = all(projection_matches)
    publication_info = publisher.get_path_commit_info(target)
    publication_delay_seconds = None
    if publication_info and publication_info.get("published_at_utc") and completion.get("completed_at_utc"):
        from datetime import datetime
        publication_delay_seconds = (datetime.fromisoformat(publication_info["published_at_utc"])
                                     - datetime.fromisoformat(completion["completed_at_utc"])).total_seconds()
    result = {
        "status": "passed" if not errors else "failed",
        "publication_commit": publication_info,
        "publication_repository": campaign.get("publication_repository"),
        "publication_branch": campaign.get("publication_branch"),
        "publication_delay_seconds_from_completion_marker": publication_delay_seconds,
        "campaign_id": args.campaign_id, "benchmark": args.benchmark,
        "graph": record.name, "graph_identity_sha256": completion.get("graph_identity_sha256"),
        "checks": checks, "trajectory_count": trajectory_count,
        "expected_trajectories": expected, "replayed_trajectories": replayed_count,
        "artifact_count": manifest["artifact_count"],
        "eva_recomputation": eva_recomputation,
        "errors": errors,
    }
    output = Path(args.output) if args.output else local_root / args.benchmark / args.campaign_id / f"verification-{record.graph_id:03d}.json"
    atomic_json(output, result)
    result["verification_file"] = str(output)
    return result
