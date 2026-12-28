"""Graph-level EVA plus paired, schedule-independent six-method execution."""
from pathlib import Path
import hashlib
import json
import platform
from dataclasses import asdict, replace
from datetime import datetime, timezone

import numpy as np
from threadpoolctl import threadpool_limits

from ..eva import solve_eva, benchmark_rank
from ..random_streams import (
    rng, seed_entropy, FACTOR, INITIAL, PROPOSAL, FALLBACK, ORDER,
)
from ..rounding import run_rounding, METHODS
from ..rounding.geometry import unit, project
from ..benchmarks.identity import source_fingerprint
from ..objective import cut_weight
from .persistence import (
    atomic_json, atomic_npz, atomic_npy, sha256,
    save_rounding_checkpoint, load_rounding_checkpoint,
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _emit(callback, event, **payload):
    if callback is not None:
        callback(event, **payload)


def _packed_hash(labels):
    return hashlib.sha256(np.packbits(np.asarray(labels, dtype=np.uint8)).tobytes()).hexdigest()


def run_graph(
    graph, root, dataset_id, graph_id, seed_count, eva_config, rounding_config,
    master=2026, resume=False, *, benchmark=None, seed_ids=None,
    graph_name=None, raw_sha256=None, source_url=None, source_format=None,
    expected_vertices=None, expected_edges=None, reference_cut=None,
    reference_status="unverified", certified_optimum=None, certificate_sha256=None,
    reference_basis=None, reference_source_url=None, reference_table=None,
    stop_on_reference_optimum=False, reference_tolerance=1e-6,
    reference_registry_path=None, reference_registry_sha256=None,
    protocol_sha256=None, hardware_fingerprint=None, event_callback=None,
):
    """Run one EVA solve and all six rounding methods for each explicit seed ID.

    ``seed_ids`` are the public cohort identifiers. The canonical 31-seed
    cohort is exactly ``0, 1, ..., 30``. Each start shares one initial normal
    and partition across methods, while proposal/fallback streams are
    method-specific and independent of execution order.
    """
    if certified_optimum is not None:
        if certificate_sha256 is None:
            raise ValueError("A certified optimum requires an audited certificate SHA-256")
        rounding_config = replace(rounding_config, certified_optimum=float(certified_optimum))
    if stop_on_reference_optimum:
        if reference_status != "published_optimum" or reference_cut is None:
            raise ValueError("Published-optimum stopping requires a published_optimum reference value")
        if not reference_basis or not reference_source_url or not reference_registry_sha256:
            raise ValueError("Published-optimum stopping requires source, URL and reference-registry SHA-256")
        if len(str(reference_registry_sha256)) != 64:
            raise ValueError("Reference-registry SHA-256 is malformed")
        rounding_config = replace(
            rounding_config, reference_target=float(reference_cut),
            stop_on_reference_target=True, reference_target_tolerance=float(reference_tolerance),
            reference_target_status="published_optimum", reference_target_source=str(reference_basis),
            reference_target_source_url=str(reference_source_url),
            reference_target_registry_sha256=str(reference_registry_sha256),
        )
    else:
        rounding_config = replace(
            rounding_config, reference_target=None, stop_on_reference_target=False,
            reference_target_tolerance=float(reference_tolerance), reference_target_status=None,
            reference_target_source=None, reference_target_source_url=None,
            reference_target_registry_sha256=None,
        )
    if benchmark is not None:
        expected = benchmark_rank(graph.n, benchmark)
        if eva_config.rank is not None and eva_config.rank != expected:
            raise ValueError("EVA rank conflicts with benchmark protocol")
        eva_config = replace(eva_config, rank=expected)
    from ..eva.backend_selection import select_eva_backend
    requested_eva_config = eva_config
    eva_config, backend_selection = select_eva_backend(graph, eva_config)
    ids = list(seed_ids) if seed_ids is not None else list(range(seed_count))
    if len(ids) != seed_count or len(ids) != len(set(ids)):
        raise ValueError("seed_ids must contain exactly `seed_count` unique values")
    if any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0 or s > 30 for s in ids):
        raise ValueError("seed IDs must be integers in the canonical range 0..30")

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        "schema_version": 3,
        "source_sha256": source_fingerprint(),
        "protocol_sha256": protocol_sha256,
        "graph_sha256": graph.digest(),
        "raw_graph_sha256": raw_sha256,
        "source_url": source_url, "source_format": source_format,
        "expected_vertices": expected_vertices, "expected_edges": expected_edges,
        "dataset_id": int(dataset_id),
        "benchmark": benchmark,
        "graph_id": int(graph_id),
        "graph_name": graph_name,
        "seed_count": seed_count,
        "seed_ids": ids,
        "master_seed": int(master),
        "factor_rng_entropy": seed_entropy(master, dataset_id, graph_id, 0, 0, FACTOR),
        "rng_derivation": "SeedSequence(master,dataset,graph,factor_start,seed_id,stream_id,method_code)",
        "eva": asdict(eva_config),
        "backend_selection_identity": {
            key: backend_selection.get(key) for key in (
                "requested_backend", "selected_backend")
        },
        "requested_backend": requested_eva_config.backend,
        "rounding": asdict(rounding_config),
        "machine": platform.node(),
        "hardware_fingerprint": hardware_fingerprint,
        "numpy": np.__version__,
    }
    identity_path = root / "identity.json"
    if identity_path.exists():
        if not resume or json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Run identity mismatch or resume not requested")
    else:
        atomic_json(identity_path, identity)

    graph_metadata = {
        "benchmark": benchmark, "graph_id": graph_id, "graph_name": graph_name,
        "vertices": graph.n, "edges": graph.m, "canonical_graph_sha256": graph.digest(),
        "raw_graph_sha256": raw_sha256, "source_url": source_url,
        "source_format": source_format, "expected_vertices": expected_vertices,
        "expected_edges": expected_edges, "reference_cut": reference_cut,
        "reference_status": reference_status,
        "reference_basis": reference_basis,
        "reference_source_url": reference_source_url,
        "reference_table": reference_table,
        "reference_registry_path": reference_registry_path,
        "reference_registry_sha256": reference_registry_sha256,
        "stop_on_reference_optimum": bool(stop_on_reference_optimum),
        "reference_tolerance": float(reference_tolerance),
        "certified_optimum": certified_optimum,
        "certificate_sha256": certificate_sha256,
        "reference_used_as_certified_optimum": certified_optimum is not None and certificate_sha256 is not None,
    }
    graph_metadata["requested_backend"] = requested_eva_config.backend
    graph_metadata["selected_backend"] = eva_config.backend
    graph_metadata["backend_selection_reason"] = backend_selection.get("selection_reason")
    atomic_json(root / "graph.json", graph_metadata)
    atomic_json(root / "backend_selection.json", backend_selection)
    _emit(event_callback, "graph_started", graph=graph_name, graph_id=graph_id,
          vertices=graph.n, edges=graph.m, graph_sha256=graph.digest())

    with threadpool_limits(limits=1):
        eva_folder = root / "eva"
        has_eva_checkpoint = (eva_folder / "checkpoint.json").exists()
        _emit(event_callback, "eva_started", graph=graph_name, backend=eva_config.backend,
              rank=eva_config.rank or benchmark_rank(graph.n, benchmark or "gset"))
        factor_rng = rng(master, dataset_id, graph_id, stream=FACTOR)
        y, state = solve_eva(
            graph, factor_rng, eva_config,
            eva_folder, resume=resume and has_eva_checkpoint,
        )
        # Persist a compact, lossless sweep trace independently of the JSON summary.
        trace = state.get("trace", {})
        if trace:
            trace_arrays = {}
            for key, values in trace.items():
                if any(value is None for value in values):
                    trace_arrays[key] = np.asarray([np.nan if value is None else value for value in values], dtype=np.float64)
                else:
                    trace_arrays[key] = np.asarray(values)
            atomic_npz(eva_folder / "trajectory.npz", **trace_arrays)
            state["trajectory_sha256"] = sha256(eva_folder / "trajectory.npz")
        state["backend"] = eva_config.backend
        state["backend_selection"] = backend_selection
        atomic_json(root / "eva_summary.json", state)
        _emit(event_callback, "eva_finished", graph=graph_name,
              stop_reason=state.get("stop_reason"), sweeps=state.get("sweep"),
              objective=state.get("objective"), elapsed_seconds=state.get("elapsed_seconds"),
              cpu_seconds=state.get("algorithm_cpu_ns", 0) / 1e9,
              gpu_device_seconds=state.get("gpu_device_seconds", 0.0))
        if state["stop_reason"] != "converged":
            coverage = {
                "status": "eva_not_converged", "completed": 0,
                "expected": seed_count * len(METHODS), "seed_count": seed_count,
                "seed_ids": ids, "methods": list(METHODS),
                "eva_stop_reason": state["stop_reason"],
            }
            atomic_json(root / "coverage.json", coverage)
            _emit(event_callback, "graph_incomplete", graph=graph_name,
                  reason="eva_not_converged", eva_stop_reason=state["stop_reason"])
            return coverage

        checkpoint = json.loads((eva_folder / "checkpoint.json").read_text(encoding="utf-8"))
        factor_id = checkpoint["sha256"]
        factor_file = eva_folder / f"factor-{checkpoint['slot']}.npy"
        atomic_json(root / "factor_reference.json", {
            "path": str(factor_file.relative_to(root)), "sha256": factor_id,
            "shape": list(y.shape), "dtype": str(y.dtype),
        })
        count = 0
        completed = []
        failures = []
        for seed_id in ids:
            seed_folder = root / f"seed-{seed_id:03d}"
            seed_folder.mkdir(parents=True, exist_ok=True)
            _emit(event_callback, "seed_started", graph=graph_name, seed_id=seed_id)
            initial_rng = rng(master, dataset_id, graph_id, seed_id=seed_id, stream=INITIAL)
            initial = initial_rng.standard_normal(y.shape[1])
            normalized_initial = unit(initial)
            normal_hash = hashlib.sha256(np.asarray(normalized_initial, dtype="<f8").tobytes()).hexdigest()
            initial_labels = (project(y, normalized_initial) > 0).astype(np.uint8)
            partition_hash = _packed_hash(initial_labels)
            initial_cut = cut_weight(graph, initial_labels)
            atomic_npy(seed_folder / "initial_normal.npy", normalized_initial)
            (seed_folder / "initial_partition.bin").write_bytes(np.packbits(initial_labels).tobytes())

            seed_identity = {
                "master_seed": int(master), "dataset_id": int(dataset_id),
                "graph_id": int(graph_id), "factor_start": 0,
                "seed_id": int(seed_id), "initial_stream": INITIAL,
                "proposal_stream": PROPOSAL, "fallback_stream": FALLBACK,
                "order_stream": ORDER, "algorithm": "PCG64",
                "initial_entropy": seed_entropy(master, dataset_id, graph_id, 0, seed_id, INITIAL),
            }
            order_rng = rng(master, dataset_id, graph_id, seed_id=seed_id, stream=ORDER)
            order = [str(x) for x in order_rng.permutation(METHODS)]
            start_metadata = {
                "seed_id": int(seed_id), "seed_identity": seed_identity,
                "initial_normal_sha256": normal_hash,
                "initial_partition_sha256": partition_hash,
                "initial_cut": float(initial_cut),
                "method_execution_order": order,
                "pairing_rule": "same initial normal and partition for all six methods",
                "method_rng_rule": "separate deterministic proposal/fallback streams keyed by method code",
            }
            atomic_json(seed_folder / "seed.json", start_metadata)
            paired = {
                "seed_identity": seed_identity,
                "initial_normal_sha256": normal_hash,
                "initial_partition_sha256": partition_hash,
                "initial_cut": float(initial_cut),
            }

            for method in order:
                folder = seed_folder / method
                path = folder / "trajectory.npz"
                receipt_path = folder / "receipt.json"
                method_rng_identity = {
                    "method": method,
                    "proposal_entropy": seed_entropy(master, dataset_id, graph_id, 0, seed_id, PROPOSAL, method),
                    "fallback_entropy": seed_entropy(master, dataset_id, graph_id, 0, seed_id, FALLBACK, method),
                }
                checkpoint_identity = {
                    "graph_sha256": graph.digest(), "factor_sha256": factor_id,
                    "seed_id": seed_id, "method": method,
                    "source_sha256": identity["source_sha256"],
                    "protocol_sha256": protocol_sha256,
                    "rounding_config": asdict(rounding_config),
                    "paired": paired, "method_rng_identity": method_rng_identity,
                }
                if receipt_path.exists():
                    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if (not path.exists() or rec.get("factor_sha256") != factor_id
                            or sha256(path) != rec.get("trajectory_sha256")
                            or any(rec.get(k) != v for k, v in paired.items())
                            or rec.get("method_rng_identity") != method_rng_identity):
                        raise ValueError(f"Existing result receipt failed identity/checksum validation: {receipt_path}")
                    with np.load(path, allow_pickle=False) as data:
                        x = np.unpackbits(data["best_partition"])[:graph.n]
                        if abs(cut_weight(graph, x) - rec["best_cut"]) > 1e-8:
                            raise ValueError(f"Existing best partition failed independent score check: {receipt_path}")
                    count += 1
                    completed.append(f"{seed_id}:{method}")
                    continue

                proposal_rng = rng(master, dataset_id, graph_id, seed_id=seed_id,
                                   stream=PROPOSAL, method=method)
                fallback_rng = rng(master, dataset_id, graph_id, seed_id=seed_id,
                                   stream=FALLBACK, method=method)
                resume_path = folder / "resume.json"
                resume_state = None
                if resume and resume_path.exists():
                    resume_state = load_rounding_checkpoint(folder, checkpoint_identity)
                callback = lambda snapshot, f=folder, ident=checkpoint_identity: save_rounding_checkpoint(f, snapshot, ident)
                _emit(event_callback, "method_started", graph=graph_name, seed_id=seed_id, method=method)
                trace, x, rec = run_rounding(
                    graph, y, method, normalized_initial, proposal_rng, fallback_rng,
                    rounding_config, checkpoint_callback=callback, resume_state=resume_state,
                )
                if rec["initial_cut"] != initial_cut:
                    raise ArithmeticError("Paired initialization mismatch")
                if cut_weight(graph, x) != rec["best_cut"]:
                    raise ArithmeticError("Independent final partition score mismatch")
                atomic_npz(path, **trace, best_partition=np.packbits(x))
                receipt = {
                    **rec, **paired, "method_rng_identity": method_rng_identity,
                    "factor_sha256": factor_id, "trajectory_sha256": sha256(path),
                    "seed_id": seed_id, "graph_sha256": graph.digest(),
                    "source_sha256": identity["source_sha256"],
                    "protocol_sha256": protocol_sha256,
                    "reference_cut": reference_cut, "reference_status": reference_status,
                     "reference_basis": reference_basis, "reference_source_url": reference_source_url,
                     "reference_table": reference_table, "reference_registry_path": reference_registry_path,
                     "reference_registry_sha256": reference_registry_sha256,
                     "stop_on_reference_optimum": bool(stop_on_reference_optimum),
                     "reference_target": float(reference_cut) if stop_on_reference_optimum else None,
                     "reference_target_tolerance": float(reference_tolerance) if stop_on_reference_optimum else None,
                     "reference_target_reached": rec.get("stop_reason") == "published_optimum_reached",
                    "certified_optimum": certified_optimum,
                    "certificate_sha256": certificate_sha256,
                    "reference_quality_percent": (100.0 * rec["best_cut"] / reference_cut) if reference_cut not in (None, 0) else None,
                }
                atomic_json(receipt_path, receipt)
                for resume_file in (folder / "resume.json", folder / "resume-0.npz", folder / "resume-1.npz"):
                    if resume_file.exists():
                        resume_file.unlink()
                count += 1
                completed.append(f"{seed_id}:{method}")
                _emit(event_callback, "method_finished", graph=graph_name, seed_id=seed_id,
                      method=method, stop_reason=rec.get("stop_reason"),
                      iterations=rec.get("iterations", rec.get("rounds")),
                      rounds=rec.get("rounds"), directions=rec.get("directions"),
                      cpu_seconds=rec.get("algorithm_cpu_seconds"),
                      elapsed_seconds=rec.get("algorithm_wall_seconds", rec.get("elapsed_seconds")),
                      best_cut=rec.get("best_cut"))
                atomic_json(root / "coverage.json", {
                    "status": "partial", "completed": count,
                    "expected": seed_count * len(METHODS), "completed_items": completed,
                    "failed_items": failures, "seed_count": seed_count,
                    "seed_ids": ids, "methods": list(METHODS),
                })
            _emit(event_callback, "seed_finished", graph=graph_name, seed_id=seed_id)

        coverage = {
            "status": "complete" if count == seed_count * len(METHODS) else "partial",
            "completed": count, "expected": seed_count * len(METHODS),
            "completed_items": completed, "failed_items": failures,
            "seed_count": seed_count, "seed_ids": ids, "methods": list(METHODS),
            "eva_stop_reason": state["stop_reason"], "factor_sha256": factor_id,
        }
        atomic_json(root / "coverage.json", coverage)
        _emit(event_callback, "graph_finished", graph=graph_name,
              status=coverage["status"], completed=coverage["completed"], expected=coverage["expected"])
        return coverage
