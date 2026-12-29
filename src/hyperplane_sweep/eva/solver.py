"""EVA multicolor coordinate-ascent solver with auditable sweep telemetry."""
from dataclasses import dataclass, asdict
from pathlib import Path
from numbers import Integral
from datetime import datetime, timezone
import time
import platform

import numpy as np
import scipy
import numba

from .coloring import color_groups
from .cpu_backend import update_rows
from .memory_planner import prescribed_rank, memory_plan
from .convergence import audit_factor
from .checkpoint import save_checkpoint, load_checkpoint
from ..benchmarks.identity import source_fingerprint
from ..objective import factor_objective


EVA_TRACE_KEYS = (
    "sweep", "objective", "relative_objective_window", "max_row_angle",
    "unit_norm_error", "stationarity_angle", "audit_performed",
    "color_update_wall_ns", "objective_eval_wall_ns", "audit_wall_ns",
    "sweep_wall_ns", "sweep_cpu_ns", "gpu_device_ns",
    "cumulative_wall_ns", "cumulative_cpu_ns", "cumulative_gpu_device_ns",
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _empty_trace():
    return {key: [] for key in EVA_TRACE_KEYS}


@dataclass(frozen=True)
class EVAConfig:
    backend: str = "cuda"
    storage: str = "resident"
    dtype: str = "float32"
    min_sweeps: int = 50
    max_sweeps: int = 10000
    objective_window: int = 20
    relative_tolerance: float = 1e-5
    angular_tolerance: float = 1e-3
    unit_tolerance: float = 1e-6
    stationarity_tolerance: float = 1e-3
    audit_interval_sweeps: int = 20
    checkpoint_seconds: float = 300.0
    cuda_workspace_bytes: int = 128 * 1024 * 1024
    rank: int | None = None
    require_cuda: bool = True


def solve_eva(graph, rng, config=EVAConfig(), folder=None, resume=False):
    c = config
    n = graph.n
    adjacency = graph.adjacency
    rank = prescribed_rank(n) if c.rank is None else c.rank
    if isinstance(rank, bool) or not isinstance(rank, Integral) or not 1 <= rank <= n:
        raise ValueError("Explicit EVA rank must be an integer in [1,n]")
    rank = int(rank)
    if c.backend not in ("cpu", "cuda") or c.storage not in ("resident", "memmap") or c.dtype not in ("float32", "float64"):
        raise ValueError("Unsupported EVA profile")
    if c.backend == "cpu" and c.require_cuda:
        raise RuntimeError(
            "CPU EVA is disabled by the production configuration. "
            "Use a physical NVIDIA CUDA device; CPU fallback is forbidden."
        )
    positive = (c.min_sweeps, c.max_sweeps, c.objective_window,
                c.audit_interval_sweeps, c.checkpoint_seconds,
                c.relative_tolerance, c.angular_tolerance,
                c.unit_tolerance, c.stationarity_tolerance,
                c.cuda_workspace_bytes)
    if min(positive) <= 0 or c.min_sweeps > c.max_sweeps:
        raise ValueError("Invalid EVA settings")

    call_started_wall = time.perf_counter_ns()
    call_started_cpu = time.process_time_ns()
    call_started_at_utc = _utc_now()
    root = Path(folder) if folder else None
    if root:
        root.mkdir(parents=True, exist_ok=True)
    if (c.storage == "memmap" or resume) and root is None:
        raise ValueError("Folder required for memmap storage or resume")
    if root and (root / "checkpoint.json").exists() and not resume:
        raise FileExistsError("Existing checkpoint: explicit resume required")

    identity = {
        "source_sha256": source_fingerprint(), "graph_sha256": graph.digest(),
        "rank": rank, "config": asdict(c), "initial_rng": rng.bit_generator.state,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "numba": numba.__version__, "threads": numba.get_num_threads(),
        "machine": platform.node(), "rng_algorithm": "PCG64",
    }
    backend = None
    if c.backend == "cuda":
        from .cuda_backend import CUDABackend
        backend = CUDABackend(c.cuda_workspace_bytes)

    if root:
        plan = memory_plan(n, rank, c.dtype, root)
        if plan["disk_free_bytes"] < 4 * plan["factor_bytes"]:
            raise MemoryError("Insufficient space for working factor, two checkpoint slots and temporary replacement")
        if c.storage == "resident" and plan["host_available_bytes"] < 2 * plan["factor_bytes"]:
            raise MemoryError("Insufficient host memory margin; choose the explicit memmap storage profile")

    if c.storage == "memmap":
        y = np.lib.format.open_memmap(root / "working.npy", mode="w+", dtype=c.dtype, shape=(n, rank))
    else:
        y = np.empty((n, rank), dtype=c.dtype)

    if resume:
        old, state = load_checkpoint(root, identity)
        for i in range(0, n, 4096):
            y[i:i + 4096] = old[i:i + 4096]
        history = list(state["history"])
        trace = {key: list(state.get("trace", _empty_trace())[key]) for key in EVA_TRACE_KEYS}
        start_sweep = int(state["sweep"])
        prior_algorithm_wall_ns = int(state.get("algorithm_wall_ns", round(state.get("elapsed_seconds", 0.0) * 1e9)))
        prior_algorithm_cpu_ns = int(state.get("algorithm_cpu_ns", 0))
        prior_algorithm_gpu_device_ns = int(state.get(
            "algorithm_gpu_device_ns",
            sum(state.get("trace", {}).get("gpu_device_ns", [])),
        ))
        prior_checkpoint_wall_ns = int(state.get("checkpoint_io_wall_ns", 0))
        first_started_at_utc = state.get("first_started_at_utc", call_started_at_utc)
        setup_wall_ns_total = int(state.get("setup_wall_ns_total", 0))
        setup_cpu_ns_total = int(state.get("setup_cpu_ns_total", 0))
        if state["stop_reason"] in ("converged", "sweep_limit"):
            # A terminal checkpoint may be durable even if the process stopped
            # before writing the final receipt. Complete that receipt without
            # executing another EVA sweep.
            if not state.get("finished_at_utc"):
                state["stop_detected_at_utc"] = state.get("stop_detected_at_utc", state.get("updated_at_utc", call_started_at_utc))
                state["finished_at_utc"] = _utc_now()
                try:
                    from datetime import datetime
                    state["calendar_elapsed_seconds"] = (datetime.fromisoformat(state["finished_at_utc"]) - datetime.fromisoformat(first_started_at_utc)).total_seconds()
                except Exception:
                    state["calendar_elapsed_seconds"] = None
                state["first_sweep_wall_ns"] = int(trace["sweep_wall_ns"][0]) if trace.get("sweep_wall_ns") else 0
                state["first_sweep_cpu_ns"] = int(trace["sweep_cpu_ns"][0]) if trace.get("sweep_cpu_ns") else 0
                state["algorithm_gpu_device_ns"] = int(state.get(
                    "algorithm_gpu_device_ns", sum(trace.get("gpu_device_ns", []))
                ))
                state["gpu_device_seconds"] = state["algorithm_gpu_device_ns"] / 1e9
                state["first_sweep_includes_backend_first_use"] = True
                state["total_active_wall_ns_excluding_resume_downtime"] = int(
                    state.get("algorithm_wall_ns", 0) + setup_wall_ns_total + prior_checkpoint_wall_ns
                )
                state["total_active_wall_seconds_excluding_resume_downtime"] = state["total_active_wall_ns_excluding_resume_downtime"] / 1e9
                state["timing_semantics"] = (
        "EVA wall time is monotonic elapsed time; CPU time is process-wide CPU-seconds "
        "including host threads and excluding GPU execution; CUDA event time measures "
        "device work during color updates and is not additive to CPU time; setup and "
        "checkpoint I/O are reported separately; calendar time includes resume downtime"
    )
                if root:
                    save_checkpoint(root, y, state)
            return y, state
    else:
        for i in range(0, n, 4096):
            z = rng.standard_normal((min(4096, n - i), rank))
            z /= np.linalg.norm(z, axis=1)[:, None]
            y[i:i + len(z)] = z
        history = [factor_objective(graph, y)]
        trace = _empty_trace()
        start_sweep = 0
        prior_algorithm_wall_ns = 0
        prior_algorithm_cpu_ns = 0
        prior_algorithm_gpu_device_ns = 0
        prior_checkpoint_wall_ns = 0
        first_started_at_utc = call_started_at_utc
        setup_wall_ns_total = 0
        setup_cpu_ns_total = 0

    colors = color_groups(graph)
    setup_wall_ns = time.perf_counter_ns() - call_started_wall
    setup_cpu_ns = time.process_time_ns() - call_started_cpu
    setup_wall_ns_total += setup_wall_ns
    setup_cpu_ns_total += setup_cpu_ns

    algorithm_started_wall = time.perf_counter_ns()
    algorithm_started_cpu = time.process_time_ns()
    last_checkpoint = time.monotonic()
    reason = "running"
    state = None

    for sweep_index in range(start_sweep + 1, c.max_sweeps + 1):
        sweep_wall_start = time.perf_counter_ns()
        sweep_cpu_start = time.process_time_ns()

        color_start = time.perf_counter_ns()
        minimum_cosine = 1.0
        if backend is not None and hasattr(backend, "begin_sweep"):
            backend.begin_sweep(adjacency, y, colors)
        for rows in colors:
            cosine = update_rows(adjacency.indptr, adjacency.indices, adjacency.data, y, rows) if backend is None else backend.update(adjacency, y, rows)
            minimum_cosine = min(minimum_cosine, cosine)
        gpu_device_ns = 0
        if backend is not None and hasattr(backend, "end_sweep"):
            measured_device_ns = backend.end_sweep(y)
            if measured_device_ns is not None:
                gpu_device_ns = int(measured_device_ns)
        color_update_wall_ns = time.perf_counter_ns() - color_start

        objective_start = time.perf_counter_ns()
        objective = factor_objective(graph, y)
        objective_eval_wall_ns = time.perf_counter_ns() - objective_start
        if not np.isfinite(objective) or objective < history[-1] - 1e-7 * max(1.0, abs(history[-1])):
            raise ArithmeticError("Objective decreased or became nonfinite")
        history.append(float(objective))
        angle = float(np.arccos(np.clip(minimum_cosine, -1.0, 1.0)))
        delta = ((objective - history[-1 - c.objective_window]) /
                 max(1.0, abs(history[-1 - c.objective_window]))) if sweep_index >= c.objective_window else None

        unit_error = None
        stationarity = None
        audit_performed = False
        audit_wall_ns = 0
        candidate_convergence = (
            sweep_index >= c.min_sweeps and delta is not None
            and -1e-7 <= delta <= c.relative_tolerance
            and angle <= c.angular_tolerance
        )
        scheduled_audit = (sweep_index % c.audit_interval_sweeps == 0)
        if candidate_convergence or scheduled_audit or sweep_index == c.max_sweeps:
            audit_start = time.perf_counter_ns()
            unit_error, stationarity = map(float, audit_factor(
                adjacency.indptr, adjacency.indices, adjacency.data, y
            ))
            audit_wall_ns = time.perf_counter_ns() - audit_start
            audit_performed = True
        if (candidate_convergence and unit_error is not None
                and unit_error <= c.unit_tolerance
                and stationarity <= c.stationarity_tolerance):
            reason = "converged"
        elif sweep_index == c.max_sweeps:
            reason = "sweep_limit"

        sweep_wall_ns = time.perf_counter_ns() - sweep_wall_start
        sweep_cpu_ns = time.process_time_ns() - sweep_cpu_start
        cumulative_wall_ns = prior_algorithm_wall_ns + time.perf_counter_ns() - algorithm_started_wall
        cumulative_cpu_ns = prior_algorithm_cpu_ns + time.process_time_ns() - algorithm_started_cpu
        prior_algorithm_gpu_device_ns += gpu_device_ns
        cumulative_gpu_device_ns = prior_algorithm_gpu_device_ns
        row = {
            "sweep": int(sweep_index),
            "objective": float(objective),
            "relative_objective_window": None if delta is None else float(delta),
            "max_row_angle": float(angle),
            "unit_norm_error": None if unit_error is None else float(unit_error),
            "stationarity_angle": None if stationarity is None else float(stationarity),
            "audit_performed": bool(audit_performed),
            "color_update_wall_ns": int(color_update_wall_ns),
            "objective_eval_wall_ns": int(objective_eval_wall_ns),
            "audit_wall_ns": int(audit_wall_ns),
            "sweep_wall_ns": int(sweep_wall_ns),
            "sweep_cpu_ns": int(sweep_cpu_ns),
            "gpu_device_ns": int(gpu_device_ns),
            "cumulative_wall_ns": int(cumulative_wall_ns),
            "cumulative_cpu_ns": int(cumulative_cpu_ns),
            "cumulative_gpu_device_ns": int(cumulative_gpu_device_ns),
        }
        for key in EVA_TRACE_KEYS:
            trace[key].append(row[key])

        state = {
            "identity": identity, "sweep": int(sweep_index),
            "objective": float(objective), "history": history, "trace": trace,
            "angle": float(angle), "relative_window": None if delta is None else float(delta),
            "unit_error": unit_error, "stationarity_angle": stationarity,
            "stop_reason": reason,
            "elapsed_seconds": cumulative_wall_ns / 1e9,
            "algorithm_wall_ns": int(cumulative_wall_ns),
            "algorithm_cpu_ns": int(cumulative_cpu_ns),
            "algorithm_gpu_device_ns": int(cumulative_gpu_device_ns),
            "gpu_device_seconds": cumulative_gpu_device_ns / 1e9,
            "checkpoint_io_wall_ns": int(prior_checkpoint_wall_ns),
            "setup_wall_ns_total": int(setup_wall_ns_total),
            "setup_cpu_ns_total": int(setup_cpu_ns_total),
            "first_started_at_utc": first_started_at_utc,
            "last_attempt_started_at_utc": call_started_at_utc,
            "updated_at_utc": _utc_now(),
            "stop_detected_at_utc": _utc_now() if reason != "running" else None,
            "convergence_criteria": {
                "min_sweeps": c.min_sweeps, "max_sweeps": c.max_sweeps,
                "objective_window": c.objective_window,
                "relative_tolerance": c.relative_tolerance,
                "angular_tolerance_radians": c.angular_tolerance,
                "unit_tolerance": c.unit_tolerance,
                "stationarity_tolerance_radians": c.stationarity_tolerance,
                "audit_interval_sweeps": c.audit_interval_sweeps,
            },
        }

        if root and (time.monotonic() - last_checkpoint >= c.checkpoint_seconds or reason != "running"):
            checkpoint_start = time.perf_counter_ns()
            checkpoint_cpu_start = time.process_time_ns()
            save_checkpoint(root, y, state)
            checkpoint_elapsed = time.perf_counter_ns() - checkpoint_start
            checkpoint_cpu_elapsed = time.process_time_ns() - checkpoint_cpu_start
            prior_checkpoint_wall_ns += checkpoint_elapsed
            # Checkpoint writes are excluded from algorithm wall/CPU budgets,
            # but their overhead is measured and reported separately.
            algorithm_started_wall += checkpoint_elapsed
            algorithm_started_cpu += checkpoint_cpu_elapsed
            state["checkpoint_io_wall_ns"] = int(prior_checkpoint_wall_ns)
            last_checkpoint = time.monotonic()
        if reason != "running":
            break

    if state is None:
        raise RuntimeError("EVA terminated without producing a sweep state")
    stop_detected_at_utc = state.get("stop_detected_at_utc") or _utc_now()
    finished_at_utc = _utc_now()
    total_algorithm_wall_ns = int(trace["cumulative_wall_ns"][-1])
    total_algorithm_cpu_ns = int(trace["cumulative_cpu_ns"][-1])
    total_algorithm_gpu_device_ns = int(trace["cumulative_gpu_device_ns"][-1])
    state["algorithm_wall_ns"] = total_algorithm_wall_ns
    state["algorithm_cpu_ns"] = total_algorithm_cpu_ns
    state["algorithm_gpu_device_ns"] = total_algorithm_gpu_device_ns
    state["gpu_device_seconds"] = total_algorithm_gpu_device_ns / 1e9
    state["elapsed_seconds"] = total_algorithm_wall_ns / 1e9
    state["checkpoint_io_wall_ns"] = int(prior_checkpoint_wall_ns)
    state["setup_wall_ns_total"] = int(setup_wall_ns_total)
    state["setup_cpu_ns_total"] = int(setup_cpu_ns_total)
    state["stop_detected_at_utc"] = stop_detected_at_utc
    state["finished_at_utc"] = finished_at_utc
    state["first_sweep_wall_ns"] = int(trace["sweep_wall_ns"][0])
    state["first_sweep_cpu_ns"] = int(trace["sweep_cpu_ns"][0])
    state["first_sweep_includes_backend_first_use"] = True
    try:
        from datetime import datetime
        state["calendar_elapsed_seconds"] = (datetime.fromisoformat(finished_at_utc) - datetime.fromisoformat(first_started_at_utc)).total_seconds()
    except Exception:
        state["calendar_elapsed_seconds"] = None
    state["total_active_wall_ns_excluding_resume_downtime"] = int(
        total_algorithm_wall_ns + setup_wall_ns_total + prior_checkpoint_wall_ns
    )
    state["total_active_wall_seconds_excluding_resume_downtime"] = state["total_active_wall_ns_excluding_resume_downtime"] / 1e9
    state["timing_semantics"] = (
        "EVA wall time is monotonic elapsed time; CPU time is process-wide CPU-seconds "
        "including host threads and excluding GPU execution; CUDA event time measures "
        "device work during color updates and is not additive to CPU time; setup and "
        "checkpoint I/O are reported separately; calendar time includes resume downtime"
    )
    if root:
        save_checkpoint(root, y, state)
    return y, state
