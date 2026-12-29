"""Independent numerical, identity, trace and artifact verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
from dataclasses import replace

from ..rounding import METHODS, RoundingConfig, run_rounding
from ..random_streams import rng, seed_entropy, FACTOR, INITIAL, PROPOSAL, FALLBACK, ORDER
from ..benchmarks.identity import source_fingerprint
from .persistence import sha256, atomic_json
from .registry import GraphRecord, load_graph


def _edge_chunks(graph, block_rows=8192):
    adjacency = graph.adjacency
    for row_start in range(0, graph.n, block_rows):
        row_end = min(graph.n, row_start + block_rows)
        block = adjacency[row_start:row_end]
        counts = np.diff(block.indptr)
        rows = np.repeat(np.arange(row_start, row_end, dtype=np.int64), counts)
        cols = block.indices.astype(np.int64, copy=False)
        keep = cols > rows
        if np.any(keep):
            edge_rows = rows[keep]
            edge_cols = cols[keep]
            edge_weights = block.data[keep]
            for offset in range(0, len(edge_rows), 50000):
                end = min(len(edge_rows), offset + 50000)
                yield edge_rows[offset:end], edge_cols[offset:end], edge_weights[offset:end]


def _independent_cut(graph, labels):
    x = np.asarray(labels)
    if x.shape != (graph.n,) or not np.all((x == 0) | (x == 1)):
        raise ValueError("Expected a binary partition")
    total = 0.0
    for rows, cols, weights in _edge_chunks(graph):
        total += float(np.sum(weights * (x[rows] != x[cols]), dtype=np.float64))
    return total


def _independent_factor_objective(graph, factor):
    total = 0.0
    for rows, cols, weights in _edge_chunks(graph):
        dots = np.einsum("ij,ij->i", np.asarray(factor[rows], dtype=np.float64),
                         np.asarray(factor[cols], dtype=np.float64), optimize=True)
        total += 0.5 * float(np.sum(weights * (1.0 - dots), dtype=np.float64))
    return total


def _independent_factor_audit(graph, factor, block_rows=8192):
    adjacency = graph.adjacency
    unit_error = 0.0
    stationarity_angle = 0.0
    for row_start in range(0, graph.n, block_rows):
        row_end = min(graph.n, row_start + block_rows)
        yy = np.asarray(factor[row_start:row_end], dtype=np.float64)
        norms = np.linalg.norm(yy, axis=1)
        unit_error = max(unit_error, float(np.max(np.abs(norms - 1.0))))
        h = np.asarray(adjacency[row_start:row_end] @ factor, dtype=np.float64)
        hn = np.linalg.norm(h, axis=1)
        denom = hn * norms
        valid = (hn > 1e-15) & (norms > 0)
        if np.any(valid):
            cosine = -np.einsum("ij,ij->i", yy[valid], h[valid], optimize=True) / denom[valid]
            angles = np.arccos(np.clip(cosine, -1.0, 1.0))
            stationarity_angle = max(stationarity_angle, float(np.max(angles)))
    return unit_error, stationarity_angle


def _labels_from_factor(factor, normal, block_rows=262144):
    labels = np.empty(factor.shape[0], dtype=np.uint8)
    block_rows = max(1, min(block_rows, 2_000_000 // factor.shape[1]))
    for start in range(0, factor.shape[0], block_rows):
        end = min(factor.shape[0], start + block_rows)
        labels[start:end] = (np.asarray(factor[start:end]) @ normal > 0).astype(np.uint8)
    return labels


def _verify_eva_trace(root, eva_state, errors):
    path = root / "eva" / "trajectory.npz"
    if not path.exists():
        errors.append("EVA sweep trajectory is missing")
        return
    if eva_state.get("trajectory_sha256") != sha256(path):
        errors.append("EVA sweep trajectory checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        required = {
            "sweep", "objective", "relative_objective_window", "max_row_angle",
            "unit_norm_error", "stationarity_angle", "audit_performed",
            "color_update_wall_ns", "objective_eval_wall_ns", "audit_wall_ns",
            "sweep_wall_ns", "sweep_cpu_ns", "gpu_device_ns",
            "cumulative_wall_ns", "cumulative_cpu_ns", "cumulative_gpu_device_ns",
        }
        missing = required.difference(data.files)
        if missing:
            errors.append(f"EVA trace fields missing: {sorted(missing)}")
            return
        sweeps = data["sweep"]
        objective = data["objective"]
        if len(sweeps) == 0 or len(objective) != len(sweeps):
            errors.append("EVA trace is empty or has inconsistent array lengths")
            return
        if not np.array_equal(sweeps, np.arange(sweeps[0], sweeps[0] + len(sweeps))):
            errors.append("EVA sweep indices are not consecutive")
        if np.any(np.diff(objective) < -1e-7 * np.maximum(1.0, np.abs(objective[:-1]))):
            errors.append("EVA objective trace is not monotone within numerical tolerance")
        for key in ("sweep_wall_ns", "sweep_cpu_ns", "gpu_device_ns",
                    "color_update_wall_ns", "objective_eval_wall_ns", "audit_wall_ns"):
            if np.any(data[key] < 0):
                errors.append(f"EVA trace contains negative timing values: {key}")
        for key in ("cumulative_wall_ns", "cumulative_cpu_ns", "cumulative_gpu_device_ns"):
            if np.any(np.diff(data[key]) < 0):
                errors.append(f"EVA cumulative timing is not monotone: {key}")
        for i, audited in enumerate(data["audit_performed"]):
            if audited:
                if not np.isfinite(data["unit_norm_error"][i]) or not np.isfinite(data["stationarity_angle"][i]):
                    errors.append(f"EVA audit row {i} is missing finite residuals")
                    break
            elif np.isfinite(data["unit_norm_error"][i]) or np.isfinite(data["stationarity_angle"][i]):
                errors.append(f"EVA unaudited row {i} unexpectedly contains audit residuals")
                break
        phase_total = data["color_update_wall_ns"] + data["objective_eval_wall_ns"] + data["audit_wall_ns"]
        if np.any(phase_total > data["sweep_wall_ns"]):
            errors.append("EVA phase timing exceeds total sweep wall time")
        if np.any(data["max_row_angle"] < 0) or np.any(~np.isfinite(data["max_row_angle"])):
            errors.append("EVA maximum row angle is invalid")
        if int(sweeps[-1]) != int(eva_state.get("sweep", -1)):
            errors.append("EVA final sweep count differs from the saved summary")
        if not np.isclose(objective[-1], eva_state.get("objective", np.nan), rtol=1e-10, atol=1e-7):
            errors.append("EVA final trace objective differs from the saved summary")
        if int(data["cumulative_wall_ns"][-1]) != int(eva_state.get("algorithm_wall_ns", -1)):
            errors.append("EVA final cumulative wall time differs from the summary")
        if int(data["cumulative_cpu_ns"][-1]) != int(eva_state.get("algorithm_cpu_ns", -1)):
            errors.append("EVA final cumulative CPU time differs from the summary")
        if int(data["cumulative_gpu_device_ns"][-1]) != int(eva_state.get("algorithm_gpu_device_ns", -1)):
            errors.append("EVA final cumulative GPU kernel time differs from the summary")
        if int(np.sum(data["gpu_device_ns"], dtype=np.int64)) != int(data["cumulative_gpu_device_ns"][-1]):
            errors.append("EVA per-sweep GPU kernel times do not sum to the cumulative GPU kernel time")
        if not np.isclose(float(eva_state.get("gpu_device_seconds", np.nan)),
                          int(data["cumulative_gpu_device_ns"][-1]) / 1e9,
                          rtol=0, atol=1e-12):
            errors.append("EVA GPU kernel seconds differ from the cumulative event trace")
        if int(data["sweep_wall_ns"][0]) != int(eva_state.get("first_sweep_wall_ns", -1)):
            errors.append("EVA first-sweep wall time differs from the summary")
        if int(data["sweep_cpu_ns"][0]) != int(eva_state.get("first_sweep_cpu_ns", -1)):
            errors.append("EVA first-sweep CPU time differs from the summary")
        if not eva_state.get("stop_detected_at_utc") or not eva_state.get("finished_at_utc"):
            errors.append("EVA stop/finish timestamps are missing")
        else:
            from datetime import datetime
            stop_dt = datetime.fromisoformat(eva_state["stop_detected_at_utc"])
            finish_dt = datetime.fromisoformat(eva_state["finished_at_utc"])
            start_dt = datetime.fromisoformat(eva_state["first_started_at_utc"])
            if not (start_dt <= stop_dt <= finish_dt):
                errors.append("EVA start/stop/finish timestamps are not ordered")
            calendar = eva_state.get("calendar_elapsed_seconds")
            if calendar is not None and not np.isclose(calendar, (finish_dt - start_dt).total_seconds(), rtol=1e-6, atol=1e-3):
                errors.append("EVA calendar elapsed time differs from UTC timestamps")
        if eva_state.get("stop_reason") == "converged":
            criteria = eva_state.get("convergence_criteria", {})
            delta = eva_state.get("relative_window")
            if int(eva_state.get("sweep", 0)) < int(criteria.get("min_sweeps", 1)):
                errors.append("EVA claims convergence before minimum sweeps")
            if delta is None or not (-1e-7 <= float(delta) <= float(criteria.get("relative_tolerance", -1))):
                errors.append("EVA convergence objective-window criterion is not satisfied")
            if float(eva_state.get("angle", np.inf)) > float(criteria.get("angular_tolerance_radians", -1)):
                errors.append("EVA convergence angular criterion is not satisfied")


def _hash_text(value):
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("ascii")
    return str(value)


def _verify_rounding_trace(data, receipt, graph, labels, errors, prefix):
    required = {
        "iteration", "round", "directions", "assignments", "intervals",
        "round_directions", "round_assignments", "round_intervals", "round_invalid",
        "cut", "best", "wall_ns", "cpu_ns",
        "iteration_wall_ns", "iteration_cpu_ns", "round_wall_ns", "round_cpu_ns",
        "stagnation_iterations", "stagnation_wall_ns", "improved", "invalid", "rss_bytes",
        "candidate_partition_sha256", "incumbent_partition_sha256", "best_partition",
    }
    missing = required.difference(data.files)
    if missing:
        errors.append(f"{prefix}: trajectory fields missing: {sorted(missing)}")
        return
    count = len(data["round"])
    if count == 0 or any(len(data[key]) != count for key in required if key not in ("best_partition",)):
        errors.append(f"{prefix}: trajectory arrays have inconsistent lengths")
        return
    if not np.array_equal(data["round"], np.arange(count)):
        errors.append(f"{prefix}: round indices are not consecutive from zero")
    if not np.array_equal(data["iteration"], data["round"]):
        errors.append(f"{prefix}: explicit iteration indices differ from round indices")
    for key in ("wall_ns", "cpu_ns", "directions", "assignments", "intervals", "invalid",
                "iteration_wall_ns", "iteration_cpu_ns", "round_wall_ns", "round_cpu_ns",
                "round_directions", "round_assignments", "round_intervals", "round_invalid",
                "stagnation_wall_ns"):
        values = data[key]
        if np.any(values < 0):
            errors.append(f"{prefix}: negative values in {key}")
        if key in ("wall_ns", "cpu_ns", "directions", "assignments", "intervals") and np.any(np.diff(values) < 0):
            errors.append(f"{prefix}: cumulative {key} is not monotone")
    best = data["best"]
    if np.any(np.diff(best) < -1e-8):
        errors.append(f"{prefix}: incumbent trace is not monotone")
    if not np.isclose(data["cut"][0], receipt.get("initial_cut", np.nan), rtol=1e-12, atol=1e-8):
        errors.append(f"{prefix}: initial candidate cut differs from receipt")
    if not np.isclose(best[0], receipt.get("initial_cut", np.nan), rtol=1e-12, atol=1e-8):
        errors.append(f"{prefix}: initial incumbent differs from receipt")
    if _hash_text(data["candidate_partition_sha256"][0]) != receipt.get("initial_partition_sha256"):
        errors.append(f"{prefix}: initial candidate partition hash differs from paired initialization")
    if _hash_text(data["incumbent_partition_sha256"][0]) != receipt.get("initial_partition_sha256"):
        errors.append(f"{prefix}: initial incumbent partition hash differs from paired initialization")
    if not np.all(np.isfinite(data["cut"])) or not np.all(np.isfinite(best)):
        errors.append(f"{prefix}: non-finite cut values in trace")
    improved = np.asarray(data["improved"], dtype=bool)
    expected_improved = np.r_[False, np.diff(best) > 1e-8]
    if not np.array_equal(improved, expected_improved):
        errors.append(f"{prefix}: improvement flags do not match incumbent changes")
    last_improvement_iteration = 0
    for i in range(1, count):
        if bool(improved[i]):
            last_improvement_iteration = int(data["iteration"][i])
        expected_stagnation_iterations = int(data["iteration"][i]) - last_improvement_iteration
        if int(data["stagnation_iterations"][i]) != expected_stagnation_iterations:
            errors.append(f"{prefix}: stagnation-iteration counter is inconsistent at iteration {i}")
            break
    if not np.isclose(best[-1], receipt.get("best_cut", np.nan), rtol=0, atol=1e-8):
        errors.append(f"{prefix}: terminal incumbent differs from receipt")
    if int(data["round"][-1]) != int(receipt.get("rounds", -1)):
        errors.append(f"{prefix}: round count differs from receipt")
    if int(data["iteration"][-1]) != int(receipt.get("iterations", receipt.get("rounds", -1))):
        errors.append(f"{prefix}: iteration count differs from receipt")
    if int(receipt.get("stagnation_iterations_at_stop", -1)) != int(data["stagnation_iterations"][-1]):
        errors.append(f"{prefix}: final stagnation-iteration count differs from receipt")
    for key, receipt_key in (("directions", "directions"), ("assignments", "assignments"), ("intervals", "candidate_intervals")):
        if int(data[key][-1]) != int(receipt.get(receipt_key, -1)):
            errors.append(f"{prefix}: {key} counter differs from receipt")
    for delta_key, cumulative_key in (("round_directions", "directions"), ("round_assignments", "assignments"),
                                      ("round_intervals", "intervals"), ("round_invalid", "invalid")):
        if int(np.sum(data[delta_key], dtype=np.int64)) != int(data[cumulative_key][-1]):
            errors.append(f"{prefix}: per-round {delta_key} do not sum to cumulative {cumulative_key}")
    if int(data["invalid"][-1]) != int(receipt.get("invalid_candidates", -1)):
        errors.append(f"{prefix}: invalid-candidate counter differs from receipt")
    method = receipt.get("method")
    configured_workers = int((receipt.get("stopping_policy") or {}).get("workers", 0))
    expected_candidate_workers = min(configured_workers, 32 if method == "phs32" else 96) if method in ("phs32", "phs96") else 1
    if int(receipt.get("configured_cpu_workers", -1)) != configured_workers:
        errors.append(f"{prefix}: configured CPU worker count differs from stopping policy")
    if int(receipt.get("effective_candidate_workers", -1)) != expected_candidate_workers:
        errors.append(f"{prefix}: effective candidate-worker count differs from method semantics")
    if method in ("gw", "hs", "chs") and not np.all(data["round_directions"][1:] == 1):
        errors.append(f"{prefix}: expected exactly one direction per round")
    elif method == "phs32" and not np.all(data["round_directions"][1:] == 32):
        errors.append(f"{prefix}: expected exactly 32 directions per batch")
    elif method == "phs96" and not np.all(data["round_directions"][1:] == 96):
        errors.append(f"{prefix}: expected exactly 96 directions per batch")
    elif method == "kmeans_nm" and not np.all(data["round_assignments"][1:] == 1):
        errors.append(f"{prefix}: expected exactly one Lloyd assignment per round")
    if method == "kmeans_nm" and np.any(data["round_directions"][1:] != 0):
        errors.append(f"{prefix}: KMeansNM must not increment direction counts")
    if method != "kmeans_nm" and np.any(data["round_assignments"][1:] != 0):
        errors.append(f"{prefix}: non-KMeans methods must not increment Lloyd assignment counts")
    if int(data["wall_ns"][-1]) != int(receipt.get("trace_wall_ns", -1)):
        errors.append(f"{prefix}: final trace wall time differs from receipt")
    if int(data["cpu_ns"][-1]) != int(receipt.get("trace_cpu_ns", -1)):
        errors.append(f"{prefix}: final trace CPU time differs from receipt")
    if not np.array_equal(data["iteration_wall_ns"], data["round_wall_ns"]):
        errors.append(f"{prefix}: iteration and round wall-time aliases differ")
    if not np.array_equal(data["iteration_cpu_ns"], data["round_cpu_ns"]):
        errors.append(f"{prefix}: iteration and round CPU-time aliases differ")
    # Per-iteration timers exclude inter-iteration orchestration/telemetry gaps;
    # cumulative active process/wall clocks include those gaps. Thus sums must
    # not exceed cumulative totals, but equality is neither expected nor valid.
    if int(np.sum(data["iteration_wall_ns"], dtype=np.int64)) > int(data["wall_ns"][-1]):
        errors.append(f"{prefix}: summed iteration wall time exceeds cumulative active wall time")
    if int(np.sum(data["iteration_cpu_ns"], dtype=np.int64)) > int(data["cpu_ns"][-1]):
        errors.append(f"{prefix}: summed iteration CPU time exceeds cumulative process CPU time")
    if int(np.sum(data["iteration_wall_ns"], dtype=np.int64)) != int(receipt.get("iteration_wall_ns_sum", -1)):
        errors.append(f"{prefix}: iteration wall-time sum differs from receipt")
    if int(np.sum(data["iteration_cpu_ns"], dtype=np.int64)) != int(receipt.get("iteration_cpu_ns_sum", -1)):
        errors.append(f"{prefix}: iteration CPU-time sum differs from receipt")
    if int(receipt.get("algorithm_wall_ns", receipt.get("wall_ns", -1))) < int(data["wall_ns"][-1]):
        errors.append(f"{prefix}: stop wall time precedes the last completed round")
    if not np.isclose(float(receipt.get("algorithm_wall_seconds", np.nan)),
                      int(receipt.get("algorithm_wall_ns", -1)) / 1e9, rtol=0, atol=1e-12):
        errors.append(f"{prefix}: algorithm wall seconds differ from nanoseconds")
    if not np.isclose(float(receipt.get("algorithm_cpu_seconds", np.nan)),
                      int(receipt.get("algorithm_cpu_ns", -1)) / 1e9, rtol=0, atol=1e-12):
        errors.append(f"{prefix}: algorithm CPU seconds differ from nanoseconds")
    if "process-wide CPU time" not in str(receipt.get("cpu_time_semantics", "")):
        errors.append(f"{prefix}: CPU-time semantics are missing or ambiguous")
    if "monotonic elapsed time" not in str(receipt.get("wall_time_semantics", "")):
        errors.append(f"{prefix}: wall-time semantics are missing or ambiguous")
    if int(receipt.get("rounds", -1)) != int(data["round"][-1]):
        errors.append(f"{prefix}: round count differs from trajectory")
    for receipt_key, trace_key in (("directions", "directions"), ("assignments", "assignments"),
                                   ("candidate_intervals", "intervals"), ("invalid_candidates", "invalid")):
        if int(receipt.get(receipt_key, -1)) != int(data[trace_key][-1]):
            errors.append(f"{prefix}: receipt {receipt_key} differs from trajectory")
    last_improvement = 0
    for i in range(count):
        if i > 0 and improved[i]:
            last_improvement = int(data["wall_ns"][i])
        expected_stagnation = int(data["wall_ns"][i]) - last_improvement
        if int(data["stagnation_wall_ns"][i]) != expected_stagnation:
            errors.append(f"{prefix}: stagnation clock is inconsistent at round {i}")
            break
    improvement_rows = np.flatnonzero(improved)
    best_row = int(improvement_rows[-1]) if len(improvement_rows) else 0
    if int(receipt.get("best_found_round", -1)) != int(data["round"][best_row]):
        errors.append(f"{prefix}: best-found round differs from improvement trace")
    if int(receipt.get("best_found_iteration", -1)) != int(data["iteration"][best_row]):
        errors.append(f"{prefix}: best-found iteration differs from improvement trace")
    if int(receipt.get("time_to_best_cpu_ns", -1)) != int(data["cpu_ns"][best_row]):
        errors.append(f"{prefix}: time-to-best CPU time differs from trace")
    if not np.isclose(receipt.get("time_to_best_cpu_seconds", np.nan),
                      data["cpu_ns"][best_row] / 1e9, rtol=0, atol=1e-12):
        errors.append(f"{prefix}: time-to-best CPU seconds differ from trace")
    if int(receipt.get("best_found_elapsed_ns", -1)) != int(data["wall_ns"][best_row]):
        errors.append(f"{prefix}: best-found elapsed time differs from improvement trace")
    if int(receipt.get("time_to_best_ns", -1)) != int(data["wall_ns"][best_row]):
        errors.append(f"{prefix}: time-to-best differs from improvement trace")
    if not np.isclose(receipt.get("time_to_best_seconds", np.nan), data["wall_ns"][best_row] / 1e9, rtol=0, atol=1e-12):
        errors.append(f"{prefix}: time-to-best seconds differ from nanosecond trace")
    if int(receipt.get("last_improvement_round", -1)) != int(data["round"][best_row]):
        errors.append(f"{prefix}: last-improvement round differs from trace")
    if int(receipt.get("last_improvement_elapsed_ns", -1)) != int(data["wall_ns"][best_row]):
        errors.append(f"{prefix}: last-improvement time differs from trace")
    stop_elapsed = int(receipt.get("algorithm_wall_ns", -1))
    last_improvement_elapsed = int(receipt.get("last_improvement_elapsed_ns", 0))
    expected_stagnation = max(0, stop_elapsed - last_improvement_elapsed)
    if int(receipt.get("stagnation_wall_ns_at_stop", -1)) != expected_stagnation:
        errors.append(f"{prefix}: stop-time stagnation does not match last-improvement timestamp")
    policy = receipt.get("stopping_policy", {})
    stop_reason = receipt.get("stop_reason")
    if not receipt.get("stop_detected_at_utc") or not receipt.get("finished_at_utc") or not receipt.get("first_started_at_utc"):
        errors.append(f"{prefix}: start/stop/finish timestamps are missing")
    else:
        from datetime import datetime
        start_dt = datetime.fromisoformat(receipt["first_started_at_utc"])
        stop_dt = datetime.fromisoformat(receipt["stop_detected_at_utc"])
        finish_dt = datetime.fromisoformat(receipt["finished_at_utc"])
        if not (start_dt <= stop_dt <= finish_dt):
            errors.append(f"{prefix}: start/stop/finish timestamps are not ordered")
        calendar = receipt.get("calendar_elapsed_seconds")
        if calendar is not None and not np.isclose(calendar, (finish_dt - start_dt).total_seconds(), rtol=1e-6, atol=1e-3):
            errors.append(f"{prefix}: calendar elapsed time differs from UTC timestamps")
    iteration_patience_stagnation_ns = None
    effective_patience_threshold_ns = None
    if stop_reason == "combined_patience":
        required_iterations = int(policy.get("iteration_patience", 0))
        required_seconds = float(policy.get("patience_seconds", 0.0))
        last_improvement_round = int(receipt.get("last_improvement_round", 0))
        observed_iterations = int(receipt.get("iterations", receipt.get("rounds", 0))) - last_improvement_round
        if policy.get("regime") != "combined_patience" or required_iterations <= 0 or observed_iterations < required_iterations:
            errors.append(f"{prefix}: combined-patience stop does not meet its iteration threshold")
        if required_seconds <= 0 or expected_stagnation < int(required_seconds * 1e9):
            errors.append(f"{prefix}: combined-patience stop does not meet its elapsed-time threshold")
        target_round = last_improvement_round + required_iterations
        if target_round >= len(data["wall_ns"]):
            errors.append(f"{prefix}: iteration-patience threshold round is missing from the trace")
        else:
            iteration_patience_stagnation_ns = max(
                0, int(data["wall_ns"][target_round]) - last_improvement_elapsed
            )
            effective_patience_threshold_ns = max(
                int(required_seconds * 1e9), iteration_patience_stagnation_ns
            )
            if receipt.get("iteration_patience_reached_round") != target_round:
                errors.append(f"{prefix}: iteration-patience reached round differs from trace")
            if receipt.get("iteration_patience_reached_stagnation_ns") != iteration_patience_stagnation_ns:
                errors.append(f"{prefix}: iteration-patience elapsed time differs from trace")
            if not np.isclose(float(receipt.get("patience_threshold_seconds", np.nan)),
                              effective_patience_threshold_ns / 1e9, rtol=0, atol=1e-9):
                errors.append(f"{prefix}: effective combined-patience threshold differs from trace")
    elif stop_reason == "iteration_patience":
        if method == "gw" and policy.get("gw_patience_enabled") is False:
            errors.append(f"{prefix}: GW cannot stop on patience under this protocol")
        if int(receipt.get("rounds", 0)) - int(receipt.get("last_improvement_round", 0)) < int(policy.get("iteration_patience", 0)):
            errors.append(f"{prefix}: iteration-patience stop does not meet its declared threshold")
    elif stop_reason == "wall_limit":
        budget = int(float(policy.get("wall_seconds", 0)) * 1e9)
        if budget <= 0 or stop_elapsed < budget:
            errors.append(f"{prefix}: wall-limit stop occurred before its declared budget")
    elif stop_reason == "published_optimum_reached":
        target = policy.get("reference_target")
        tolerance = float(policy.get("reference_target_tolerance", 0.0))
        if not policy.get("stop_on_reference_target") or target is None:
            errors.append(f"{prefix}: published-optimum stop has no enabled reference target")
        elif tolerance <= 0 or abs(float(best[-1]) - float(target)) > tolerance:
            errors.append(f"{prefix}: published-optimum stop did not reach the pinned target within tolerance")
        elif float(best[-1]) > float(target) + tolerance:
            errors.append(f"{prefix}: observed cut exceeds the published optimum; reference/objective mapping is inconsistent")
        else:
            reached_rows = np.flatnonzero(best >= float(target) - tolerance)
            if len(reached_rows) == 0 or int(reached_rows[0]) != len(best) - 1:
                errors.append(f"{prefix}: trajectory continued after first reaching its published optimum")
        if receipt.get("certified_optimum_claimed") is not False:
            errors.append(f"{prefix}: published reference hit was incorrectly labelled as a mathematical certificate")
    elif stop_reason == "iteration_limit":
        if int(receipt.get("iterations", receipt.get("rounds", 0))) < int(policy.get("max_iterations", policy.get("max_rounds", 0))):
            errors.append(f"{prefix}: iteration-limit stop occurred before its declared maximum")
    elif stop_reason == "direction_budget":
        if int(receipt.get("directions", 0)) < int(policy.get("direction_budget", 0)):
            errors.append(f"{prefix}: direction-budget stop occurred before its declared budget")
    elif stop_reason == "stable_labels":
        if method != "kmeans_nm" or not receipt.get("stable_labels_at_stop", False):
            errors.append(f"{prefix}: stable-label stop is not supported by receipt/method")
    elif method == "kmeans_nm" and receipt.get("stable_labels_at_stop", False):
        errors.append(f"{prefix}: stable-label flag is set without a stable-label stop reason")
    expected_overshoot = 0
    if stop_reason == "combined_patience":
        expected_overshoot = max(0, expected_stagnation - int(effective_patience_threshold_ns or 0))
    elif stop_reason == "wall_limit":
        expected_overshoot = max(0, stop_elapsed - int(float(policy.get("wall_seconds", 0)) * 1e9))
    if int(receipt.get("stop_overshoot_ns", -1)) != expected_overshoot:
        errors.append(f"{prefix}: stop overshoot does not match the declared threshold")
    declared_budget = policy.get("wall_seconds")
    expected_budget_overshoot = (
        max(0, stop_elapsed - int(float(declared_budget) * 1e9))
        if declared_budget is not None and policy.get("regime") in ("time", "combined_patience") else 0
    )
    if int(receipt.get("wall_budget_overshoot_ns", -1)) != expected_budget_overshoot:
        errors.append(f"{prefix}: wall-budget overshoot does not match the declared cap")
    final_hash = hashlib.sha256(np.packbits(np.asarray(labels, dtype=np.uint8)).tobytes()).hexdigest()
    if _hash_text(data["incumbent_partition_sha256"][-1]) != final_hash:
        errors.append(f"{prefix}: final incumbent partition hash differs from saved partition")
    for key in ("candidate_partition_sha256", "incumbent_partition_sha256"):
        if any(len(_hash_text(value)) != 64 for value in data[key]):
            errors.append(f"{prefix}: malformed partition hash in {key}")
            break
    if int(data["rss_bytes"].max()) != int(receipt.get("peak_rss_bytes", -1)):
        errors.append(f"{prefix}: peak RSS differs from receipt")


def _replay_one_method(graph, factor, normal, method, receipt, identity, seed_id, errors):
    """Replay exactly the recorded number of rounds, independent of time stops."""
    prefix = f"seed {seed_id} method {method} replay"
    try:
        original = RoundingConfig(**identity["rounding"])
        recorded_rounds = int(receipt["rounds"])
        if recorded_rounds > 0:
            replay_config = replace(
                original, regime="patience", iteration_patience=recorded_rounds + 1,
                max_rounds=recorded_rounds, wall_seconds=max(original.wall_seconds, 1.0e12),
                checkpoint_every_rounds=max(original.checkpoint_every_rounds, recorded_rounds + 1),
            )
        else:
            replay_config = original
        proposal_rng = rng(identity["master_seed"], identity["dataset_id"], identity["graph_id"],
                           seed_id=seed_id, stream=PROPOSAL, method=method)
        fallback_rng = rng(identity["master_seed"], identity["dataset_id"], identity["graph_id"],
                           seed_id=seed_id, stream=FALLBACK, method=method)
        replay_trace, replay_partition, replay_summary = run_rounding(
            graph, factor, method, normal, proposal_rng, fallback_rng, replay_config
        )
        original_path = Path(receipt["_trajectory_path"])
        with np.load(original_path, allow_pickle=False) as original_data:
            keys = ("iteration", "round", "directions", "assignments", "intervals",
                    "round_directions", "round_assignments", "round_intervals", "round_invalid", "invalid",
                    "cut", "best", "improved", "candidate_partition_sha256",
                    "incumbent_partition_sha256")
            for key in keys:
                left = np.asarray(original_data[key])
                right = np.asarray(replay_trace[key])
                if key in ("candidate_partition_sha256", "incumbent_partition_sha256"):
                    if left.dtype.kind == "S":
                        left = np.char.decode(left, "ascii")
                    if right.dtype.kind == "S":
                        right = np.char.decode(right, "ascii")
                if left.shape != right.shape:
                    errors.append(f"{prefix}: replay trace length differs for {key}")
                    return False
                if key in ("cut", "best"):
                    if not np.allclose(left, right, rtol=0, atol=1e-8):
                        errors.append(f"{prefix}: replay values differ for {key}")
                        return False
                elif not np.array_equal(left, right):
                    errors.append(f"{prefix}: replay values differ for {key}")
                    return False
            original_partition = np.unpackbits(original_data["best_partition"])[:graph.n]
        if not np.array_equal(original_partition, replay_partition):
            errors.append(f"{prefix}: replay final partition differs")
            return False
        if not np.isclose(replay_summary["best_cut"], receipt["best_cut"], rtol=1e-12, atol=1e-8):
            errors.append(f"{prefix}: replay final cut differs")
            return False
        return True
    except Exception as exc:
        errors.append(f"{prefix}: replay exception: {type(exc).__name__}: {exc}")
        return False


def verify_graph(graph_root, record, expected_seeds, seed_ids, replay_seed_ids=None):
    root = Path(graph_root)
    errors = []
    checks = []
    try:
        graph, raw_sha = load_graph(GraphRecord(**record))
        checks.append("raw_graph_checksum_and_parser")
        identity = json.loads((root / "identity.json").read_text(encoding="utf-8"))
        if identity.get("graph_sha256") != graph.digest():
            errors.append("canonical graph hash differs from run identity")
        if identity.get("seed_ids") != list(seed_ids):
            errors.append("graph identity seed IDs differ from campaign seed IDs")
        expected_factor_entropy = seed_entropy(identity["master_seed"], identity["dataset_id"], identity["graph_id"], 0, 0, FACTOR)
        if identity.get("factor_rng_entropy") != expected_factor_entropy:
            errors.append("EVA factor RNG entropy differs from the documented derivation")
        graph_meta = json.loads((root / "graph.json").read_text(encoding="utf-8"))
        if graph_meta.get("raw_graph_sha256") != raw_sha:
            errors.append("raw graph hash differs from graph metadata")
        for key in (
            "reference_cut", "reference_status", "reference_basis", "reference_source_url",
            "reference_table", "reference_registry_path", "reference_registry_sha256",
            "stop_on_reference_optimum", "reference_tolerance",
        ):
            expected_value = record.get(key)
            actual_value = graph_meta.get(key)
            if key in ("reference_cut", "reference_tolerance") and expected_value is not None:
                if actual_value is None or not np.isclose(float(actual_value), float(expected_value), rtol=0, atol=1e-12):
                    errors.append(f"graph reference metadata field {key} differs from the frozen dataset registry")
            elif actual_value != expected_value:
                errors.append(f"graph reference metadata field {key} differs from the frozen dataset registry")

        eva_state = json.loads((root / "eva_summary.json").read_text(encoding="utf-8"))
        if eva_state.get("stop_reason") != "converged":
            errors.append(f"EVA did not converge: {eva_state.get('stop_reason')}")
        factor_ref = json.loads((root / "factor_reference.json").read_text(encoding="utf-8"))
        factor_path = root / factor_ref["path"]
        if sha256(factor_path) != factor_ref["sha256"]:
            errors.append("EVA factor checksum mismatch")
        factor = np.load(factor_path, mmap_mode="r", allow_pickle=False)
        if list(factor.shape) != factor_ref["shape"]:
            errors.append("EVA factor shape mismatch")
        objective = _independent_factor_objective(graph, factor)
        if not np.isclose(objective, eva_state["objective"], rtol=1e-7, atol=1e-6):
            errors.append("EVA objective does not match independent recomputation")
        unit_error, stationarity = _independent_factor_audit(graph, factor)
        if not np.isclose(unit_error, eva_state["unit_error"], rtol=1e-4, atol=1e-8):
            errors.append("EVA unit-norm residual differs from stored audit")
        if not np.isclose(stationarity, eva_state["stationarity_angle"], rtol=1e-4, atol=1e-8):
            errors.append("EVA stationarity residual differs from stored audit")
        _verify_eva_trace(root, eva_state, errors)
        checks.extend(["factor_checksum", "factor_shape", "factor_objective", "factor_feasibility_audit", "eva_sweep_trace"])

        trajectory_count = 0
        replayed_trajectories = 0
        replay_selection = set(replay_seed_ids or [])
        for seed_id in seed_ids:
            seed_folder = root / f"seed-{seed_id:03d}"
            seed_file = seed_folder / "seed.json"
            if not seed_file.exists():
                errors.append(f"seed {seed_id}: seed metadata missing")
                continue
            seed_meta = json.loads(seed_file.read_text(encoding="utf-8"))
            normal = np.load(seed_folder / "initial_normal.npy", allow_pickle=False)
            expected_seed_identity = {
                "master_seed": identity["master_seed"],
                "dataset_id": identity["dataset_id"],
                "graph_id": identity["graph_id"],
                "factor_start": 0, "seed_id": seed_id,
                "initial_stream": INITIAL, "proposal_stream": PROPOSAL,
                "fallback_stream": FALLBACK, "order_stream": ORDER,
                "algorithm": "PCG64",
                "initial_entropy": seed_entropy(identity["master_seed"], identity["dataset_id"], identity["graph_id"], 0, seed_id, INITIAL),
            }
            if seed_meta.get("seed_identity") != expected_seed_identity:
                errors.append(f"seed {seed_id}: seed metadata identity mismatch")
            regenerated = rng(identity["master_seed"], identity["dataset_id"], identity["graph_id"],
                              seed_id=seed_id, stream=INITIAL).standard_normal(factor.shape[1])
            regenerated = regenerated / np.linalg.norm(regenerated)
            if not np.array_equal(np.asarray(normal, dtype=np.float64), regenerated):
                errors.append(f"seed {seed_id}: stored initial normal is not reproduced by its PCG64 identity")
            normal_hash = hashlib.sha256(np.asarray(normal, dtype="<f8").tobytes()).hexdigest()
            initial_labels = _labels_from_factor(factor, normal)
            saved_initial = np.frombuffer((seed_folder / "initial_partition.bin").read_bytes(), dtype=np.uint8)
            if not np.array_equal(np.packbits(initial_labels), saved_initial):
                errors.append(f"seed {seed_id}: initial partition mismatch")
            initial_cut = _independent_cut(graph, initial_labels)
            partition_hash = hashlib.sha256(np.packbits(initial_labels).tobytes()).hexdigest()
            if seed_meta.get("initial_normal_sha256") != normal_hash:
                errors.append(f"seed {seed_id}: initial normal hash mismatch")
            if seed_meta.get("initial_partition_sha256") != partition_hash:
                errors.append(f"seed {seed_id}: initial partition hash mismatch")
            if not np.isclose(seed_meta.get("initial_cut", np.nan), initial_cut, rtol=1e-12, atol=1e-8):
                errors.append(f"seed {seed_id}: initial cut mismatch")
            order = seed_meta.get("method_execution_order", [])
            if len(order) != len(METHODS) or set(order) != set(METHODS):
                errors.append(f"seed {seed_id}: method execution order is incomplete or invalid")

            for method in METHODS:
                folder = seed_folder / method
                receipt_path = folder / "receipt.json"
                trajectory_path = folder / "trajectory.npz"
                prefix = f"seed {seed_id} method {method}"
                if not receipt_path.exists() or not trajectory_path.exists():
                    errors.append(f"{prefix}: missing receipt or trajectory")
                    continue
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if receipt.get("method") != method:
                    errors.append(f"{prefix}: receipt method field mismatch")
                if receipt.get("seed_id") != seed_id:
                    errors.append(f"{prefix}: receipt seed ID mismatch")
                if receipt.get("seed_identity") != expected_seed_identity:
                    errors.append(f"{prefix}: seed identity mismatch")
                expected_method_rng = {
                    "method": method,
                    "proposal_entropy": seed_entropy(identity["master_seed"], identity["dataset_id"], identity["graph_id"], 0, seed_id, PROPOSAL, method),
                    "fallback_entropy": seed_entropy(identity["master_seed"], identity["dataset_id"], identity["graph_id"], 0, seed_id, FALLBACK, method),
                }
                if receipt.get("method_rng_identity") != expected_method_rng:
                    errors.append(f"{prefix}: method-specific RNG identity mismatch")
                if receipt.get("graph_sha256") != graph.digest():
                    errors.append(f"{prefix}: graph identity mismatch")
                if receipt.get("stop_reason") == "certified_optimum":
                    if not (graph_meta.get("reference_used_as_certified_optimum")
                            and graph_meta.get("certificate_sha256")
                            and receipt.get("certificate_sha256") == graph_meta.get("certificate_sha256")):
                        errors.append(f"{prefix}: certified-optimum stop lacks an audited certificate")
                    if receipt.get("best_cut", -np.inf) < float(graph_meta.get("certified_optimum", np.inf)) - float(receipt.get("stopping_policy", {}).get("optimality_tolerance", 0.0)):
                        errors.append(f"{prefix}: certified-optimum stop did not reach the certified target")
                target_enabled = bool(record.get("stop_on_reference_optimum", False))
                target = record.get("reference_cut") if target_enabled else None
                target_tolerance = float(record.get("reference_tolerance", 1e-6))
                if bool(receipt.get("stop_on_reference_optimum", False)) != target_enabled:
                    errors.append(f"{prefix}: receipt reference-stop policy differs from the dataset registry")
                if target_enabled:
                    if record.get("reference_status") != "published_optimum":
                        errors.append(f"{prefix}: reference-stop target is not classified as a published optimum")
                    if receipt.get("reference_target") is None or not np.isclose(float(receipt["reference_target"]), float(target), rtol=0, atol=1e-12):
                        errors.append(f"{prefix}: receipt reference target differs from the pinned optimum")
                    if receipt.get("reference_status") != "published_optimum":
                        errors.append(f"{prefix}: receipt does not preserve published-optimum status")
                    if receipt.get("reference_registry_sha256") != record.get("reference_registry_sha256"):
                        errors.append(f"{prefix}: receipt reference-registry checksum differs")
                    best_cut = float(receipt.get("best_cut", -np.inf))
                    if best_cut > float(target) + target_tolerance:
                        errors.append(f"{prefix}: observed cut exceeds the published optimum; reference/objective mapping is inconsistent")
                    reached = best_cut >= float(target) - target_tolerance
                    if reached and receipt.get("stop_reason") != "published_optimum_reached":
                        errors.append(f"{prefix}: trajectory failed to stop immediately after reaching the published optimum")
                    if receipt.get("stop_reason") == "published_optimum_reached" and not reached:
                        errors.append(f"{prefix}: published-optimum stop reason is recorded without reaching the target")
                    if receipt.get("certified_optimum_claimed") is not False:
                        errors.append(f"{prefix}: published reference value is incorrectly labelled as a certificate")
                elif receipt.get("reference_target") is not None or receipt.get("stop_on_reference_optimum"):
                    errors.append(f"{prefix}: non-BiqMac reference was incorrectly enabled as a stopping target")
                if sha256(trajectory_path) != receipt.get("trajectory_sha256"):
                    errors.append(f"{prefix}: trajectory checksum mismatch")
                if receipt.get("factor_sha256") != factor_ref["sha256"]:
                    errors.append(f"{prefix}: factor identity mismatch")
                if receipt.get("stopping_policy") != identity.get("rounding"):
                    errors.append(f"{prefix}: receipt stopping policy differs from graph identity")
                if receipt.get("terminal_checkpoint_io_included") is not False:
                    errors.append(f"{prefix}: terminal checkpoint I/O scope is not declared")
                if receipt.get("initial_normal_sha256") != normal_hash:
                    errors.append(f"{prefix}: initial normal identity mismatch")
                if receipt.get("initial_partition_sha256") != partition_hash:
                    errors.append(f"{prefix}: paired partition identity mismatch")
                if not np.isclose(receipt.get("initial_cut", np.nan), initial_cut, rtol=1e-12, atol=1e-8):
                    errors.append(f"{prefix}: initial cut mismatch")
                with np.load(trajectory_path, allow_pickle=False) as data:
                    labels = np.unpackbits(data["best_partition"])[:graph.n]
                    score = _independent_cut(graph, labels)
                    if not np.isclose(score, receipt["best_cut"], rtol=1e-12, atol=1e-8):
                        errors.append(f"{prefix}: final cut mismatch")
                    _verify_rounding_trace(data, receipt, graph, labels, errors, prefix)
                if seed_id in replay_selection:
                    replay_receipt = dict(receipt)
                    replay_receipt["_trajectory_path"] = str(trajectory_path)
                    if _replay_one_method(graph, factor, normal, method, replay_receipt, identity, seed_id, errors):
                        replayed_trajectories += 1
                trajectory_count += 1
        expected = expected_seeds * len(METHODS)
        if trajectory_count != expected:
            errors.append(f"trajectory coverage mismatch: {trajectory_count}/{expected}")
        checks.extend(["seed_reconstruction", "paired_initializations", "method_rng_independence",
                       "trajectory_checksums", "independent_cut_scores", "iteration_timing_and_stopping_trace", "coverage"])
        return {"status": "passed" if not errors else "failed", "checks": checks,
                "trajectory_count": trajectory_count, "expected_trajectories": expected,
                "replayed_trajectories": replayed_trajectories,
                "replay_seed_ids": sorted(replay_selection), "errors": errors}
    except Exception as exc:
        return {"status": "failed", "checks": checks, "trajectory_count": 0,
                "expected_trajectories": expected_seeds * len(METHODS),
                "errors": errors + [f"verification exception: {type(exc).__name__}: {exc}"]}


def _verify_event_log(root, errors):
    path = root / "events.jsonl"
    if not path.exists():
        errors.append("campaign event log is missing")
        return 0
    count = 0
    last_monotonic_by_attempt = {}
    last_elapsed_by_attempt = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            event = json.loads(line)
            required = ("timestamp_utc", "process_monotonic_ns", "attempt_elapsed_ns", "process_id", "attempt", "event")
            if not all(key in event for key in required):
                errors.append(f"event log line {line_number}: required metadata missing")
            key = (event.get("process_id"), event.get("attempt"))
            current_monotonic = int(event.get("process_monotonic_ns", 0))
            if key in last_monotonic_by_attempt and current_monotonic < last_monotonic_by_attempt[key]:
                errors.append(f"event log line {line_number}: monotonic timestamp moved backwards within an attempt")
            last_monotonic_by_attempt[key] = current_monotonic
            current_elapsed = int(event.get("attempt_elapsed_ns", -1))
            if current_elapsed < 0 or (key in last_elapsed_by_attempt and current_elapsed < last_elapsed_by_attempt[key]):
                errors.append(f"event log line {line_number}: attempt elapsed clock is invalid or nonmonotone")
            last_elapsed_by_attempt[key] = current_elapsed
            from datetime import datetime
            datetime.fromisoformat(event["timestamp_utc"])
            count += 1
        except Exception as exc:
            errors.append(f"event log line {line_number}: invalid JSON ({exc})")
    digest_file = root / "events.jsonl.sha256"
    if digest_file.exists():
        expected = digest_file.read_text(encoding="ascii").split()[0]
        if sha256(path) != expected:
            errors.append("campaign event log checksum mismatch")
    elif count and (root / "artifact_manifest.json").exists():
        errors.append("campaign event log checksum sidecar is missing")
    return count


def _verify_artifact_manifest(root, errors):
    path = root / "artifact_manifest.json"
    if not path.exists():
        return "not_created"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    entries = manifest.get("artifacts", [])
    seen = set()
    for entry in entries:
        rel = entry.get("path", "")
        posix_path = PurePosixPath(rel)
        if not rel or "\\" in rel or posix_path.is_absolute() or ".." in posix_path.parts or rel in seen:
            errors.append(f"artifact manifest contains unsafe or duplicate path: {rel}")
            continue
        seen.add(rel)
        artifact = root / rel
        if artifact.is_symlink() or not artifact.is_file():
            errors.append(f"artifact missing or is a symlink: {rel}")
            continue
        if artifact.stat().st_size != entry.get("size_bytes"):
            errors.append(f"artifact size mismatch: {rel}")
        if sha256(artifact) != entry.get("sha256"):
            errors.append(f"artifact checksum mismatch: {rel}")
    if len(entries) != manifest.get("artifact_count"):
        errors.append("artifact manifest count does not match entries")
    total_size = sum(int(item.get("size_bytes", 0)) for item in entries)
    if total_size != int(manifest.get("total_size_bytes", -1)):
        errors.append("artifact manifest total byte count does not match entries")
    excluded_names = {"artifact_manifest.json", "verification.json", "experiment_manifest.json", "experiment_manifest.sha256", ".campaign.lock"}
    expected_paths = set()
    for candidate in root.rglob("*"):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        rel = candidate.relative_to(root).as_posix()
        if candidate.name in excluded_names or rel.startswith("reports/"):
            continue
        if candidate.name.endswith((".tmp", ".partial")) or ".tmp." in candidate.name:
            continue
        expected_paths.add(rel)
    unlisted = sorted(expected_paths - seen)
    if unlisted:
        errors.append(f"immutable artifacts missing from artifact manifest: {unlisted[:10]}")
    return "passed" if not errors else "failed"


def verify_campaign(run_dir, replay_seed_ids=None):
    root = Path(run_dir)
    manifest_path = root / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    manifest_sidecar = root / "experiment_manifest.sha256"
    expected_sidecar = f"{sha256(manifest_path)}  {manifest_path.name}"
    if not manifest_sidecar.exists() or manifest_sidecar.read_text(encoding="utf-8").strip() != expected_sidecar:
        errors.append("experiment manifest checksum sidecar is missing or invalid")
    required_campaign_files = (
        "protocol.yaml", "dataset_manifest.json", "hardware.json", "hardware_final.json",
        "environment.json", "environment-lock.txt", "execution.json", "resource_usage.json",
        "events.jsonl", "events.jsonl.sha256", "reference_registry.csv",
    )
    for required_name in required_campaign_files:
        if not (root / required_name).is_file():
            errors.append(f"required campaign artifact is missing: {required_name}")
    protocol_path = root / "protocol.yaml"
    if not protocol_path.exists() or sha256(protocol_path) != manifest.get("protocol_sha256"):
        errors.append("frozen protocol snapshot is missing or its checksum differs")
    if source_fingerprint() != manifest.get("source_fingerprint_sha256"):
        errors.append("current source fingerprint differs from the recorded campaign source")
    dataset_path = root / "dataset_manifest.json"
    if not dataset_path.exists() or sha256(dataset_path) != manifest.get("dataset_manifest_sha256"):
        errors.append("frozen selected-dataset manifest is missing or its checksum differs")
    else:
        dataset_manifest = json.loads(dataset_path.read_text(encoding="utf-8"))
        if dataset_manifest.get("benchmark") != manifest.get("config", {}).get("benchmark"):
            errors.append("dataset manifest benchmark differs from campaign manifest")
        if dataset_manifest.get("seed_ids") != manifest.get("config", {}).get("seed_ids"):
            errors.append("dataset manifest seed IDs differ from campaign manifest")
        expected_records = []
        for item in manifest.get("graphs", []):
            stable_record = dict(item["record"])
            stable_record.pop("path", None)
            expected_records.append(stable_record)
        if dataset_manifest.get("selected_graphs") != expected_records:
            errors.append("dataset manifest graph identities differ from campaign manifest")
        registry_snapshot = dataset_manifest.get("registry_snapshot")
        if registry_snapshot:
            registry_file = root / registry_snapshot
            if not registry_file.exists() or sha256(registry_file) != dataset_manifest.get("registry_sha256"):
                errors.append("frozen dataset registry snapshot is missing or its checksum differs")
            current_registry = Path(__file__).resolve().parents[3] / dataset_manifest.get("registry_path", "")
            if current_registry.exists() and sha256(current_registry) != dataset_manifest.get("registry_sha256"):
                errors.append("current dataset registry differs from the frozen registry snapshot")
        reference_snapshot = dataset_manifest.get("reference_registry_snapshot")
        reference_file = root / reference_snapshot if reference_snapshot else None
        if reference_file is None or not reference_file.is_file() or sha256(reference_file) != dataset_manifest.get("reference_registry_sha256"):
            errors.append("frozen benchmark reference-registry snapshot is missing or its checksum differs")
        current_reference = Path(__file__).resolve().parents[3] / dataset_manifest.get("reference_registry_path", "")
        if not current_reference.is_file() or sha256(current_reference) != dataset_manifest.get("reference_registry_sha256"):
            errors.append("current benchmark reference registry differs from the frozen snapshot")
    seed_ids = manifest["config"].get("seed_ids", [])
    if (not seed_ids or len(seed_ids) != len(set(seed_ids))
            or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > 30 for seed in seed_ids)):
        errors.append("campaign seed IDs are invalid; expected unique integers in 0..30")
    if manifest["config"].get("seed_count") != len(seed_ids):
        errors.append("campaign seed count differs from the explicit seed ID list")
    if manifest["config"].get("methods") != list(METHODS):
        errors.append("campaign method list differs from the six-method protocol")
    environment_path = root / "environment.json"
    lock_path = root / "environment-lock.txt"
    if not environment_path.exists() or not lock_path.exists():
        errors.append("software environment metadata or pip-freeze lock is missing")
    else:
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        if sha256(lock_path) != environment.get("pip_freeze_sha256"):
            errors.append("pip-freeze lock checksum differs from environment metadata")
        if environment.get("source_fingerprint_sha256") != manifest.get("source_fingerprint_sha256"):
            errors.append("environment source fingerprint differs from campaign manifest")
    event_count = _verify_event_log(root, errors)
    results = {}
    if replay_seed_ids is not None and not set(replay_seed_ids).issubset(set(seed_ids)):
        errors.append("requested replay seed IDs are not a subset of this campaign")
        replay_seed_ids = []
    for item in manifest["graphs"]:
        graph_root = root / item["directory"]
        if not graph_root.exists():
            results[item["name"]] = {"status": "failed", "errors": ["graph run directory missing"],
                                      "trajectory_count": 0, "expected_trajectories": len(seed_ids) * len(METHODS)}
        else:
            identity_path = graph_root / "identity.json"
            if identity_path.exists():
                graph_identity = json.loads(identity_path.read_text(encoding="utf-8"))
                for key, expected_value in (("source_sha256", manifest.get("source_fingerprint_sha256")),
                                            ("protocol_sha256", manifest.get("protocol_sha256")),
                                            ("hardware_fingerprint", manifest.get("hardware_fingerprint")),
                                            ("master_seed", manifest["config"].get("master_seed")),
                                            ("seed_ids", seed_ids)):
                    if graph_identity.get(key) != expected_value:
                        errors.append(f"{item['name']}: graph identity field {key} differs from campaign manifest")
                base_eva = manifest["config"].get("eva_config", {})
                actual_eva = graph_identity.get("eva", {})
                for key, value in base_eva.items():
                    if key != "rank" and actual_eva.get(key) != value:
                        errors.append(f"{item['name']}: EVA configuration field {key} differs from campaign manifest")
                base_rounding = dict(manifest["config"].get("rounding_config", {}))
                actual_rounding = dict(graph_identity.get("rounding", {}))
                if actual_rounding.get("certified_optimum") is not None:
                    base_rounding["certified_optimum"] = actual_rounding["certified_optimum"]
                record = item["record"]
                target_enabled = bool(record.get("stop_on_reference_optimum", False))
                expected_target_fields = {
                    "reference_target": float(record["reference_cut"]) if target_enabled else None,
                    "stop_on_reference_target": target_enabled,
                    "reference_target_tolerance": float(record.get("reference_tolerance", 1e-6)),
                    "reference_target_status": record.get("reference_status") if target_enabled else None,
                    "reference_target_source": record.get("reference_basis") if target_enabled else None,
                    "reference_target_source_url": record.get("reference_source_url") if target_enabled else None,
                    "reference_target_registry_sha256": record.get("reference_registry_sha256") if target_enabled else None,
                }
                for key, expected_value in expected_target_fields.items():
                    if actual_rounding.get(key) != expected_value:
                        errors.append(f"{item['name']}: graph rounding reference field {key} differs from its frozen registry row")
                    base_rounding[key] = expected_value
                if actual_rounding != base_rounding:
                    errors.append(f"{item['name']}: rounding configuration differs from campaign manifest")
            results[item["name"]] = verify_graph(
                graph_root, item["record"], len(seed_ids), seed_ids, replay_seed_ids=replay_seed_ids
            )
    artifact_manifest_path = root / "artifact_manifest.json"
    if artifact_manifest_path.exists():
        if sha256(artifact_manifest_path) != manifest.get("artifact_manifest_sha256"):
            errors.append("artifact manifest checksum differs from experiment manifest")
        artifact_status = _verify_artifact_manifest(root, errors)
    else:
        artifact_status = "not_created"
        errors.append("immutable artifact manifest is missing")
    passed = sum(v["status"] == "passed" for v in results.values())
    report = {
        "schema_version": 2, "run_id": manifest["run_id"], "graphs": results,
        "passed_graphs": passed, "expected_graphs": len(results),
        "event_count": event_count, "artifact_manifest_status": artifact_status,
        "campaign_checks": ["experiment_manifest_checksum", "frozen_protocol_hash", "dataset_manifest", "source_fingerprint", "event_log", "artifact_manifest_checksum", "artifact_inventory"],
        "campaign_errors": errors,
        "replay_requested_seed_ids": sorted(set(replay_seed_ids or [])),
        "replayed_trajectories": sum(v.get("replayed_trajectories", 0) for v in results.values()),
        "status": "passed" if passed == len(results) and results and not errors and artifact_status == "passed" else "failed",
    }
    atomic_json(root / "verification.json", report)
    return report
