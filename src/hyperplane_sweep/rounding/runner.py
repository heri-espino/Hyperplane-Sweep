"""Six rounding methods with paired starts, detailed traces and resumable state."""
from datetime import datetime, timezone
from dataclasses import asdict
import hashlib
import time

import numpy as np
import psutil
from scipy import sparse
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

from .geometry import unit, project, tangent
from .goemans_williamson import propose
from .spherical_kmeans import lloyd_step
from .hyperplane_sweep.arc_search import sweep
from .hyperplane_sweep.centroid_directions import centroid_tangent
from .hyperplane_sweep.parallel_directions import batch
from .stopping import RoundingConfig
from ..objective import cut_weight

METHODS = ("gw", "kmeans_nm", "hs", "chs", "phs32", "phs96")
WIDTH = {"phs32": 32, "phs96": 96}
TRACE_KEYS = (
    "iteration", "round", "directions", "assignments", "intervals",
    "round_directions", "round_assignments", "round_intervals", "round_invalid",
    "cut", "best", "wall_ns", "cpu_ns",
    "iteration_wall_ns", "iteration_cpu_ns", "round_wall_ns", "round_cpu_ns",
    "stagnation_iterations", "stagnation_wall_ns", "improved", "invalid", "rss_bytes",
    "candidate_partition_sha256", "incumbent_partition_sha256",
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _partition_hash(labels):
    return hashlib.sha256(np.packbits(np.asarray(labels, dtype=np.uint8)).tobytes()).hexdigest()


def _trace_lists(trace):
    return {key: np.asarray(trace[key]).tolist() for key in TRACE_KEYS}


def _calendar_elapsed_seconds(started_at, finished_at):
    try:
        from datetime import datetime
        return (datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)).total_seconds()
    except Exception:
        return None


def _published_optimum_reached(best, config):
    """Check a published target without mislabelling it as a certificate."""
    if not config.stop_on_reference_target:
        return False
    delta = float(best) - float(config.reference_target)
    tolerance = float(config.reference_target_tolerance)
    if delta > tolerance:
        raise ArithmeticError(
            "Observed cut exceeds the published BiqMac optimum by more than "
            f"the configured tolerance: best={best}, target={config.reference_target}, "
            f"tolerance={tolerance}. Check graph identity, objective convention and reference mapping."
        )
    return delta >= -tolerance


def _run_rounding_impl(
    graph, y, method, initial, proposal_rng, fallback_rng,
    config=RoundingConfig(), *, checkpoint_callback=None, resume_state=None, candidate_executor=None,
):
    c = config
    patience_enabled = method != "gw" or c.gw_patience_enabled
    if method not in METHODS:
        raise ValueError(f"Unknown rounding method: {method}")
    if c.regime not in ("patience", "directions", "time", "combined_patience"):
        raise ValueError("Unsupported stopping regime")
    if min(c.workers, c.iteration_patience, c.patience_seconds, c.max_rounds,
           c.direction_budget, c.wall_seconds, c.checkpoint_every_rounds,
           c.checkpoint_seconds) <= 0:
        raise ValueError("Invalid rounding profile")
    if c.certified_optimum is not None and not np.isfinite(c.certified_optimum):
        raise ValueError("Certified optimum must be finite")
    if not np.isfinite(c.reference_target_tolerance) or c.reference_target_tolerance <= 0:
        raise ValueError("Published-reference tolerance must be finite and positive")
    if c.stop_on_reference_target:
        if c.certified_optimum is not None:
            raise ValueError("Do not mix a published reference target with a separate certified-optimum target")
        if c.reference_target is None or not np.isfinite(c.reference_target):
            raise ValueError("Reference-target stopping requires a finite published optimum")
        if c.reference_target_status != "published_optimum":
            raise ValueError("Reference-target stopping requires reference_status='published_optimum'")
        if not c.reference_target_source or not c.reference_target_source_url:
            raise ValueError("Reference-target stopping requires source and source URL provenance")
        digest = str(c.reference_target_registry_sha256 or "").lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("Reference-target stopping requires a valid SHA-256-pinned reference registry")
    elif any(value is not None for value in (
        c.reference_target, c.reference_target_status, c.reference_target_source,
        c.reference_target_source_url, c.reference_target_registry_sha256,
    )):
        raise ValueError("Reference target metadata is present while reference-target stopping is disabled")
    if y.ndim != 2 or y.shape[0] != graph.n or y.shape[1] < 2:
        raise ValueError("Incompatible factor; rank >=2 required")

    process = psutil.Process()
    attempt_started_at_utc = _utc_now()
    if resume_state is None:
        first_started_at_utc = attempt_started_at_utc
        resume_count = 0
        warmup_wall_ns = 0
        warmup_cpu_ns = 0
        checkpoint_wall_ns = 0
        r = unit(initial)
        x = (project(y, r) > 0).astype(np.uint8)
        current = x.copy()
        best = cut_weight(graph, x)
        initial_cut = best
        initial_hash = _partition_hash(x)
        traces = {
            "iteration": [0], "round": [0], "directions": [0], "assignments": [0],
            "intervals": [0], "round_directions": [0],
            "round_assignments": [0], "round_intervals": [0],
            "round_invalid": [0], "cut": [best], "best": [best],
            "wall_ns": [0], "cpu_ns": [0],
            "iteration_wall_ns": [0], "iteration_cpu_ns": [0],
            "round_wall_ns": [0], "round_cpu_ns": [0], "stagnation_iterations": [0], "stagnation_wall_ns": [0],
            "improved": [False], "invalid": [0],
            "rss_bytes": [int(process.memory_info().rss)],
            "candidate_partition_sha256": [initial_hash],
            "incumbent_partition_sha256": [initial_hash],
        }
        directions = assignments = intervals = invalid = rounds = 0
        last_improvement_round = 0
        last_improvement_elapsed_ns = 0
        best_found_round = 0
        best_found_elapsed_ns = 0
        improved = False
        prior_wall_ns = prior_cpu_ns = 0
        resume_stop_reason = ""
        resume_stable_labels_at_stop = False
        terminal_stop_wall_ns = None
        terminal_stop_cpu_ns = None
        terminal_stop_detected_at_utc = None
        terminal_checkpoint_saved = False
    else:
        state = resume_state
        first_started_at_utc = state.get("first_started_at_utc", attempt_started_at_utc)
        resume_count = int(state.get("resume_count", 0)) + 1
        warmup_wall_ns = int(state.get("warmup_wall_ns", 0))
        warmup_cpu_ns = int(state.get("warmup_cpu_ns", 0))
        checkpoint_wall_ns = int(state.get("checkpoint_wall_ns", 0))
        r = np.asarray(state["r"], dtype=float)
        x = np.asarray(state["x"], dtype=np.uint8)
        current = np.asarray(state["current"], dtype=np.uint8)
        best = float(state["best"])
        initial_cut = float(state["initial_cut"])
        traces = {k: list(state["traces"][k]) for k in TRACE_KEYS}
        directions = int(state["directions"])
        assignments = int(state["assignments"])
        intervals = int(state["intervals"])
        invalid = int(state["invalid"])
        rounds = int(state["rounds"])
        last_improvement_round = int(state["last_improvement_round"])
        last_improvement_elapsed_ns = int(state["last_improvement_elapsed_ns"])
        best_found_round = int(state.get("best_found_round", last_improvement_round))
        best_found_elapsed_ns = int(state.get("best_found_elapsed_ns", last_improvement_elapsed_ns))
        improved = bool(state["improved"])
        prior_wall_ns = int(state["elapsed_wall_ns"])
        prior_cpu_ns = int(state["elapsed_cpu_ns"])
        resume_stop_reason = str(state.get("stop_reason", ""))
        resume_stable_labels_at_stop = bool(state.get("stable_labels_at_stop", False))
        terminal_stop_wall_ns = state.get("stop_elapsed_wall_ns")
        terminal_stop_cpu_ns = state.get("stop_elapsed_cpu_ns")
        terminal_stop_detected_at_utc = state.get("stop_detected_at_utc")
        terminal_checkpoint_saved = bool(resume_stop_reason)
        proposal_rng.bit_generator.state = state["proposal_rng_state"]
        fallback_rng.bit_generator.state = state["fallback_rng_state"]
        if cut_weight(graph, x) != best:
            raise ValueError("Rounding checkpoint incumbent does not match its partition")

    # JIT compilation / first-use setup is measured separately and excluded
    # from the algorithm's per-method time budget.
    warmup_wall_start = time.perf_counter_ns()
    warmup_cpu_start = time.process_time_ns()
    if method in ("hs", "chs", "phs32", "phs96"):
        # Compile the Numba arc kernel on a two-vertex synthetic CSR graph.
        # Never spend an uncounted full-graph sweep as a warm-up. Match index
        # and value dtypes so the compiled signature is the same as the real CSR.
        dummy_indptr = np.asarray([0, 1, 2], dtype=graph.adjacency.indptr.dtype)
        dummy_indices = np.asarray([1, 0], dtype=graph.adjacency.indices.dtype)
        dummy_data = np.asarray([1.0, 1.0], dtype=graph.adjacency.data.dtype)
        dummy_adjacency = sparse.csr_matrix((dummy_data, dummy_indices, dummy_indptr), shape=(2, 2))
        dummy_graph = SimpleNamespace(adjacency=dummy_adjacency, n=2)
        dummy_y = np.zeros((2, y.shape[1]), dtype=y.dtype)
        dummy_y[0, 0] = 1.0
        dummy_y[1, 1] = 1.0
        z = np.zeros_like(r)
        z[np.argmin(np.abs(r))] = 1.0
        dummy_labels = (project(dummy_y, r) > 0).astype(np.uint8)
        dummy_baseline = cut_weight(dummy_graph, dummy_labels)
        sweep(dummy_graph, dummy_y, r, tangent(r, z), dummy_labels, dummy_baseline)
    warmup_wall_ns += time.perf_counter_ns() - warmup_wall_start
    warmup_cpu_ns += time.process_time_ns() - warmup_cpu_start

    w0 = time.perf_counter_ns()
    p0 = time.process_time_ns()
    last_checkpoint_round = rounds
    last_checkpoint_time = time.monotonic()
    reason = resume_stop_reason
    stable_labels_at_stop = resume_stable_labels_at_stop

    if not reason and c.certified_optimum is not None and best >= c.certified_optimum - c.optimality_tolerance:
        reason = "certified_optimum"
    elif not reason and _published_optimum_reached(best, c):
        reason = "published_optimum_reached"

    while not reason:
        elapsed_wall_ns = prior_wall_ns + time.perf_counter_ns() - w0
        if c.regime in ("time", "combined_patience") and elapsed_wall_ns >= int(c.wall_seconds * 1e9):
            reason = "wall_limit"
            break
        if c.regime == "directions" and method != "kmeans_nm" and directions >= c.direction_budget:
            reason = "direction_budget"
            break
        if rounds >= c.max_rounds:
            reason = "iteration_limit"
            break
        if patience_enabled and c.regime == "patience" and rounds - last_improvement_round >= c.iteration_patience:
            reason = "iteration_patience"
            break
        if patience_enabled and c.regime == "combined_patience":
            iteration_stagnation = rounds - last_improvement_round
            elapsed_stagnation_ns = elapsed_wall_ns - last_improvement_elapsed_ns
            if (iteration_stagnation >= c.iteration_patience
                    and elapsed_stagnation_ns >= int(c.patience_seconds * 1e9)):
                reason = "combined_patience"
                break

        round_start_wall_ns = time.perf_counter_ns()
        round_start_cpu_ns = time.process_time_ns()
        rounds += 1
        directions_before = directions
        assignments_before = assignments
        intervals_before = intervals
        invalid_before = invalid
        stable = False
        rr = r
        xx = x
        if method == "kmeans_nm":
            xx, value, stable = lloyd_step(graph, y, current, fallback_rng)
            current = xx
            assignments += 1
            intervals += 1
        elif method == "gw":
            rr, xx, value = propose(graph, y, proposal_rng.standard_normal(y.shape[1]))
            directions += 1
            intervals += 1
        elif method in WIDTH:
            width = WIDTH[method] if c.regime != "directions" else min(WIDTH[method], c.direction_budget - directions)
            z = proposal_rng.standard_normal((width, y.shape[1]))
            rr, xx, value, iv, inv, _ = batch(
                graph, y, r, x, best, z, min(c.workers, width),
                executor=candidate_executor,
            )
            directions += width
            intervals += iv
            invalid += inv
        else:
            z = proposal_rng.standard_normal(y.shape[1])
            v = centroid_tangent(y, x, r, z, improved) if method == "chs" else tangent(r, z)
            rr, xx, value, iv, ok = sweep(graph, y, r, v, x, best)
            directions += 1
            intervals += iv
            invalid += int(not ok)

        improved = value > best + 1e-8
        if improved:
            best = float(value)
            x = xx.copy()
            r = rr.copy()
        # Capture iteration duration immediately after algorithm work. This is
        # distinct from cumulative process/wall time, which also includes
        # inter-iteration orchestration and telemetry overhead.
        round_end_wall_ns = time.perf_counter_ns()
        round_end_cpu_ns = time.process_time_ns()
        iteration_wall_ns = round_end_wall_ns - round_start_wall_ns
        iteration_cpu_ns = round_end_cpu_ns - round_start_cpu_ns
        now_wall_ns = prior_wall_ns + round_end_wall_ns - w0
        now_cpu_ns = prior_cpu_ns + round_end_cpu_ns - p0
        if improved:
            last_improvement_round = rounds
            last_improvement_elapsed_ns = now_wall_ns
            best_found_round = rounds
            best_found_elapsed_ns = now_wall_ns

        row = {
            "iteration": rounds,
            "round": rounds,
            "directions": directions,
            "assignments": assignments,
            "intervals": intervals,
            "round_directions": directions - directions_before,
            "round_assignments": assignments - assignments_before,
            "round_intervals": intervals - intervals_before,
            "round_invalid": invalid - invalid_before,
            "cut": float(value),
            "best": float(best),
            "wall_ns": int(now_wall_ns),
            "cpu_ns": int(now_cpu_ns),
            "iteration_wall_ns": int(iteration_wall_ns),
            "iteration_cpu_ns": int(iteration_cpu_ns),
            "round_wall_ns": int(iteration_wall_ns),
            "round_cpu_ns": int(iteration_cpu_ns),
            "stagnation_iterations": int(rounds - last_improvement_round),
            "stagnation_wall_ns": int(now_wall_ns - last_improvement_elapsed_ns),
            "improved": bool(improved),
            "invalid": invalid,
            "rss_bytes": int(process.memory_info().rss),
            "candidate_partition_sha256": _partition_hash(xx),
            "incumbent_partition_sha256": _partition_hash(x),
        }
        for key in TRACE_KEYS:
            traces[key].append(row[key])
        if c.certified_optimum is not None and best >= c.certified_optimum - c.optimality_tolerance:
            reason = "certified_optimum"
        elif _published_optimum_reached(best, c):
            reason = "published_optimum_reached"
        elif stable:
            reason = "stable_labels"
            stable_labels_at_stop = True
        if reason:
            terminal_stop_wall_ns = prior_wall_ns + time.perf_counter_ns() - w0
            terminal_stop_cpu_ns = prior_cpu_ns + time.process_time_ns() - p0
            terminal_stop_detected_at_utc = _utc_now()

        checkpoint_due = (
            checkpoint_callback is not None
            and (rounds - last_checkpoint_round >= c.checkpoint_every_rounds
                 or time.monotonic() - last_checkpoint_time >= c.checkpoint_seconds
                 or bool(reason))
        )
        if checkpoint_due:
            checkpoint_wall_start = time.perf_counter_ns()
            checkpoint_cpu_start = time.process_time_ns()
            checkpoint_callback({
                "r": r.copy(), "x": x.copy(), "current": current.copy(),
                "best": float(best), "initial_cut": float(initial_cut),
                "traces": _trace_lists(traces), "directions": directions,
                "assignments": assignments, "intervals": intervals,
                "invalid": invalid, "rounds": rounds,
                "last_improvement_round": last_improvement_round,
                "last_improvement_elapsed_ns": last_improvement_elapsed_ns,
                "best_found_round": best_found_round,
                "best_found_elapsed_ns": best_found_elapsed_ns,
                "improved": improved,
                "elapsed_wall_ns": int(terminal_stop_wall_ns if reason else now_wall_ns),
                "elapsed_cpu_ns": int(terminal_stop_cpu_ns if reason else now_cpu_ns),
                "stop_reason": reason,
                "stable_labels_at_stop": stable_labels_at_stop,
                "stop_elapsed_wall_ns": terminal_stop_wall_ns,
                "stop_elapsed_cpu_ns": terminal_stop_cpu_ns,
                "stop_detected_at_utc": terminal_stop_detected_at_utc,
                "first_started_at_utc": first_started_at_utc,
                "resume_count": resume_count,
                "warmup_wall_ns": int(warmup_wall_ns),
                "warmup_cpu_ns": int(warmup_cpu_ns),
                "checkpoint_wall_ns": int(checkpoint_wall_ns),
                "proposal_rng_state": proposal_rng.bit_generator.state,
                "fallback_rng_state": fallback_rng.bit_generator.state,
            })
            checkpoint_elapsed_wall = time.perf_counter_ns() - checkpoint_wall_start
            checkpoint_elapsed_cpu = time.process_time_ns() - checkpoint_cpu_start
            if not reason:
                checkpoint_wall_ns += checkpoint_elapsed_wall
            # Checkpoint I/O is excluded from the algorithm budget. The final
            # terminal checkpoint is also excluded from the periodic-I/O sum.
            w0 += checkpoint_elapsed_wall
            p0 += checkpoint_elapsed_cpu
            last_checkpoint_round = rounds
            last_checkpoint_time = time.monotonic()
            if reason:
                terminal_checkpoint_saved = True

    if not reason:
        raise RuntimeError("Rounding runner exited without a terminal stopping reason")
    if terminal_stop_wall_ns is None:
        terminal_stop_wall_ns = prior_wall_ns + time.perf_counter_ns() - w0
        terminal_stop_cpu_ns = prior_cpu_ns + time.process_time_ns() - p0
        terminal_stop_detected_at_utc = _utc_now()

    # Persist the terminal stopping state even when the stop condition was
    # detected at the top of the loop (for example a wall-time or patience cap).
    # A crash after this atomic checkpoint can therefore resume without taking
    # an extra, scientifically unrequested iteration.
    if checkpoint_callback is not None and not terminal_checkpoint_saved:
        checkpoint_wall_start = time.perf_counter_ns()
        checkpoint_cpu_start = time.process_time_ns()
        checkpoint_callback({
            "r": r.copy(), "x": x.copy(), "current": current.copy(),
            "best": float(best), "initial_cut": float(initial_cut),
            "traces": _trace_lists(traces), "directions": directions,
            "assignments": assignments, "intervals": intervals,
            "invalid": invalid, "rounds": rounds,
            "last_improvement_round": last_improvement_round,
            "last_improvement_elapsed_ns": last_improvement_elapsed_ns,
            "best_found_round": best_found_round,
            "best_found_elapsed_ns": best_found_elapsed_ns,
            "improved": improved, "elapsed_wall_ns": int(terminal_stop_wall_ns),
            "elapsed_cpu_ns": int(terminal_stop_cpu_ns),
            "stop_reason": reason, "stable_labels_at_stop": stable_labels_at_stop,
            "stop_elapsed_wall_ns": int(terminal_stop_wall_ns),
            "stop_elapsed_cpu_ns": int(terminal_stop_cpu_ns),
            "stop_detected_at_utc": terminal_stop_detected_at_utc,
            "first_started_at_utc": first_started_at_utc,
            "resume_count": resume_count,
            "warmup_wall_ns": int(warmup_wall_ns),
            "warmup_cpu_ns": int(warmup_cpu_ns),
            "checkpoint_wall_ns": int(checkpoint_wall_ns),
            "proposal_rng_state": proposal_rng.bit_generator.state,
            "fallback_rng_state": fallback_rng.bit_generator.state,
        })
        checkpoint_elapsed_wall = time.perf_counter_ns() - checkpoint_wall_start
        checkpoint_elapsed_cpu = time.process_time_ns() - checkpoint_cpu_start
        # Terminal checkpoint I/O is included in calendar elapsed time but
        # excluded from the periodic checkpoint-I/O accumulator.
        w0 += checkpoint_elapsed_wall
        p0 += checkpoint_elapsed_cpu
        terminal_checkpoint_saved = True

    stop_elapsed_wall_ns = int(terminal_stop_wall_ns)
    stop_elapsed_cpu_ns = int(terminal_stop_cpu_ns)
    stop_detected_at_utc = terminal_stop_detected_at_utc
    trace_wall_ns = int(traces["wall_ns"][-1])
    trace_cpu_ns = int(traces["cpu_ns"][-1])
    if cut_weight(graph, x) != best:
        raise ArithmeticError("Final cut audit failed")
    result_trace = {k: np.asarray(v) for k, v in traces.items()}
    finished_at_utc = _utc_now()
    stagnation_ns = max(0, stop_elapsed_wall_ns - last_improvement_elapsed_ns)
    configured_patience_ns = int(c.patience_seconds * 1e9) if c.regime == "combined_patience" else None
    iteration_patience_reached_round = None
    iteration_patience_reached_stagnation_ns = None
    effective_patience_threshold_ns = configured_patience_ns
    if reason == "combined_patience":
        iteration_patience_reached_round = int(last_improvement_round + c.iteration_patience)
        if iteration_patience_reached_round >= len(result_trace["wall_ns"]):
            raise RuntimeError("Combined-patience stop has no recorded iteration at which iteration patience was reached")
        iteration_patience_reached_stagnation_ns = max(
            0, int(result_trace["wall_ns"][iteration_patience_reached_round]) - int(last_improvement_elapsed_ns)
        )
        effective_patience_threshold_ns = max(
            int(configured_patience_ns), int(iteration_patience_reached_stagnation_ns)
        )
    budget_ns = (int(c.wall_seconds * 1e9)
                 if c.regime in ("time", "combined_patience") else None)
    if reason == "combined_patience":
        stop_overshoot_ns = max(0, stagnation_ns - int(effective_patience_threshold_ns))
    elif reason == "wall_limit":
        stop_overshoot_ns = max(0, stop_elapsed_wall_ns - int(budget_ns))
    else:
        stop_overshoot_ns = 0
    wall_budget_overshoot_ns = (
        max(0, stop_elapsed_wall_ns - int(budget_ns)) if budget_ns is not None else 0
    )

    best_found_cpu_ns = int(result_trace["cpu_ns"][best_found_round])
    # Keep the receipt policy byte-for-byte identical to the graph identity.
    # Verification can read max_rounds directly; duplicate alias keys would make
    # an otherwise identical policy compare unequal.
    stopping_policy_receipt = asdict(c)
    summary = {
        "method": method,
        # Compact restart state; the trace and best partition already exist
        # in trajectory.npz, so do not save a second copy of them.
        "terminal_state": {
            "schema_version": 1,
            "r": np.asarray(r, dtype=np.float64).tolist(),
            "current_packed_hex": np.packbits(current).tobytes().hex() if method == "kmeans_nm" else None,
            "improved": bool(improved),
            "proposal_rng_state": proposal_rng.bit_generator.state,
            "fallback_rng_state": fallback_rng.bit_generator.state,
        },
        "configured_cpu_workers": int(c.workers),
        "effective_candidate_workers": int(min(c.workers, WIDTH[method])) if method in WIDTH else 1,
        "candidate_parallelism": (
            f"{min(c.workers, WIDTH[method])} concurrent CPU candidate workers"
            if method in WIDTH else "one native candidate/update per iteration"
        ),
        "initial_cut": float(initial_cut), "best_cut": float(best),
        "stop_reason": reason, "stable_labels_at_stop": stable_labels_at_stop,
        "rounds": rounds, "iterations": rounds, "directions": directions,
        "assignments": assignments, "candidate_intervals": intervals,
        "invalid_candidates": invalid,
        "algorithm_wall_ns": int(stop_elapsed_wall_ns), "algorithm_cpu_ns": int(stop_elapsed_cpu_ns),
        "algorithm_wall_seconds": stop_elapsed_wall_ns / 1e9,
        "algorithm_cpu_seconds": stop_elapsed_cpu_ns / 1e9,
        "trace_wall_ns": int(trace_wall_ns), "trace_cpu_ns": int(trace_cpu_ns),
        "iteration_wall_ns_sum": int(np.sum(result_trace["iteration_wall_ns"], dtype=np.int64)),
        "iteration_cpu_ns_sum": int(np.sum(result_trace["iteration_cpu_ns"], dtype=np.int64)),
        "iteration_wall_seconds_sum": float(np.sum(result_trace["iteration_wall_ns"], dtype=np.int64) / 1e9),
        "iteration_cpu_seconds_sum": float(np.sum(result_trace["iteration_cpu_ns"], dtype=np.int64) / 1e9),
        "wall_ns": int(stop_elapsed_wall_ns), "cpu_ns": int(stop_elapsed_cpu_ns),
        "elapsed_seconds": stop_elapsed_wall_ns / 1e9,
        "warmup_wall_ns": int(warmup_wall_ns), "warmup_cpu_ns": int(warmup_cpu_ns),
        "checkpoint_io_wall_ns": int(checkpoint_wall_ns),
        "terminal_checkpoint_io_included": False,
        "checkpoint_io_timing_scope": "observed non-terminal checkpoint writes; terminal checkpoint excluded; a crash before final receipt may omit the last periodic write",
        "active_wall_ns_excluding_resume_downtime": int(stop_elapsed_wall_ns + warmup_wall_ns + checkpoint_wall_ns),
        "calendar_elapsed_seconds": _calendar_elapsed_seconds(first_started_at_utc, finished_at_utc),
        "first_started_at_utc": first_started_at_utc,
        "last_attempt_started_at_utc": attempt_started_at_utc,
        "stop_detected_at_utc": stop_detected_at_utc,
        "finished_at_utc": finished_at_utc,
        "resume_count": resume_count,
        "time_to_best_ns": int(best_found_elapsed_ns),
        "time_to_best_seconds": best_found_elapsed_ns / 1e9,
        "time_to_best_wall_seconds": best_found_elapsed_ns / 1e9,
        "time_to_best_cpu_ns": best_found_cpu_ns,
        "time_to_best_cpu_seconds": best_found_cpu_ns / 1e9,
        "best_found_round": int(best_found_round),
        "best_found_iteration": int(best_found_round),
        "best_found_elapsed_ns": int(best_found_elapsed_ns),
        "last_improvement_round": int(last_improvement_round),
        "last_improvement_iteration": int(last_improvement_round),
        "stagnation_iterations_at_stop": int(rounds - last_improvement_round),
        "last_improvement_elapsed_ns": int(last_improvement_elapsed_ns),
        "stagnation_wall_ns_at_stop": int(stagnation_ns),
        "stagnation_seconds_at_stop": stagnation_ns / 1e9,
        "stopping_regime": c.regime,
        "stopping_policy": stopping_policy_receipt,
        "wall_budget_seconds": c.wall_seconds if c.regime in ("time", "combined_patience") else None,
        "iteration_patience": c.iteration_patience if patience_enabled and c.regime in ("patience", "combined_patience") else None,
        "patience_seconds": c.patience_seconds if patience_enabled and c.regime == "combined_patience" else None,
        "iteration_patience_reached_round": iteration_patience_reached_round,
        "iteration_patience_reached_stagnation_ns": iteration_patience_reached_stagnation_ns,
        "patience_threshold_seconds": (effective_patience_threshold_ns / 1e9) if effective_patience_threshold_ns is not None else None,
        "cpu_time_semantics": "process-wide CPU time; includes all threads in this process, excludes GPU execution and child processes",
        "wall_time_semantics": "monotonic elapsed time; cumulative algorithm time includes inter-iteration orchestration but excludes JIT warmup, checkpoint I/O and resume downtime",
        "iteration_time_semantics": "per-iteration wall and process CPU deltas measured directly around candidate generation and the complete native algorithm iteration; cumulative totals may exceed the sum of per-iteration durations due to inter-iteration orchestration",
        "stop_overshoot_ns": int(stop_overshoot_ns),
        "wall_budget_overshoot_ns": int(wall_budget_overshoot_ns),
        "peak_rss_bytes": int(np.max(result_trace["rss_bytes"])),
        "certified_optimum_claimed": reason == "certified_optimum",
        "stop_on_reference_target": bool(c.stop_on_reference_target),
        "reference_target": float(c.reference_target) if c.stop_on_reference_target else None,
        "reference_target_tolerance": float(c.reference_target_tolerance),
        "reference_target_status": c.reference_target_status,
        "reference_target_source": c.reference_target_source,
        "reference_target_source_url": c.reference_target_source_url,
        "reference_target_registry_sha256": c.reference_target_registry_sha256,
        "published_optimum_reached": reason == "published_optimum_reached",
        "reference_target_absolute_error": (
            abs(float(best) - float(c.reference_target))
            if c.stop_on_reference_target else None
        ),
        "timing_semantics": (
            "CPU-seconds are process-wide and include threads in this process; wall seconds are monotonic elapsed time. "
            "Cumulative algorithm clocks exclude JIT warmup, checkpoint I/O and resume downtime. Direct iteration "
            "durations exclude inter-iteration orchestration; their sums may be lower than cumulative totals."
        ),
    }
    return result_trace, x, summary


def run_rounding(
    graph, y, method, initial, proposal_rng, fallback_rng,
    config=RoundingConfig(), *, checkpoint_callback=None, resume_state=None,
):
    """Run one method, retaining a persistent CPU candidate pool for PHS."""
    if method in WIDTH:
        with ThreadPoolExecutor(
            max_workers=int(config.workers), thread_name_prefix=f"{method}-candidate"
        ) as executor:
            return _run_rounding_impl(
                graph, y, method, initial, proposal_rng, fallback_rng, config,
                checkpoint_callback=checkpoint_callback, resume_state=resume_state,
                candidate_executor=executor,
            )
    return _run_rounding_impl(
        graph, y, method, initial, proposal_rng, fallback_rng, config,
        checkpoint_callback=checkpoint_callback, resume_state=resume_state,
        candidate_executor=None,
    )
