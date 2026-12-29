"""Machine-readable and CSV summaries derived only from verified receipts."""
import csv
import json
from pathlib import Path
from collections import defaultdict

from ..rounding import METHODS
from .persistence import atomic_json
from .verification import verify_campaign


def build_report(run_dir, *, verification=None, manifest=None):
    root = Path(run_dir)
    if verification is None:
        verification = verify_campaign(root)
    if manifest is None:
        manifest = json.loads((root / "experiment_manifest.json").read_text(encoding="utf-8"))
    rows = []
    grouped = defaultdict(list)
    for item in manifest["graphs"]:
        if not (root / item["directory"]).exists():
            continue
        for seed_id in manifest["config"]["seed_ids"]:
            for method in METHODS:
                receipt_path = root / item["directory"] / f"seed-{seed_id:03d}" / method / "receipt.json"
                if not receipt_path.exists():
                    continue
                rec = json.loads(receipt_path.read_text(encoding="utf-8"))
                row = {
                    "graph": item["name"], "graph_id": item["graph_id"], "seed_id": seed_id,
                    "method": method, "best_cut": rec["best_cut"],
                    "initial_cut": rec["initial_cut"],
                    "algorithm_wall_seconds": rec.get("algorithm_wall_ns", rec.get("wall_ns", 0)) / 1e9,
                    "algorithm_cpu_seconds": rec.get("algorithm_cpu_ns", rec.get("cpu_ns", 0)) / 1e9,
                    "cpu_time_semantics": rec.get("cpu_time_semantics"),
                    "wall_time_semantics": rec.get("wall_time_semantics"),
                    "trace_wall_seconds": rec.get("trace_wall_ns", 0) / 1e9,
                    "trace_cpu_seconds": rec.get("trace_cpu_ns", 0) / 1e9,
                    "iterations": rec.get("iterations", rec.get("rounds")),
                    "rounds": rec.get("rounds"),
                    "iteration_wall_seconds_sum": rec.get("iteration_wall_seconds_sum"),
                    "iteration_cpu_seconds_sum": rec.get("iteration_cpu_seconds_sum"),
                    "configured_rounding_workers": rec.get("configured_cpu_workers"),
                    "effective_candidate_workers": rec.get("effective_candidate_workers"),
                    "rounding_workers": rec.get("effective_candidate_workers"),
                    "iteration_patience": rec.get("iteration_patience"),
                    "patience_seconds": rec.get("patience_seconds"),
                    "stagnation_iterations_at_stop": rec.get("stagnation_iterations_at_stop"),
                    "invalid_candidates": rec.get("invalid_candidates"),
                    "warmup_seconds": rec.get("warmup_wall_ns", 0) / 1e9,
                    "checkpoint_io_seconds": rec.get("checkpoint_io_wall_ns", 0) / 1e9,
                    "calendar_elapsed_seconds": rec.get("calendar_elapsed_seconds"),
                    "time_to_best_seconds": rec.get("time_to_best_seconds"),
                    "time_to_best_cpu_seconds": rec.get("time_to_best_cpu_seconds"),
                    "best_found_iteration": rec.get("best_found_iteration", rec.get("best_found_round")),
                    "stagnation_seconds_at_stop": rec.get("stagnation_seconds_at_stop"),
                    "wall_budget_seconds": rec.get("wall_budget_seconds"),
                    "stop_overshoot_seconds": rec.get("stop_overshoot_ns", 0) / 1e9,
                    "wall_budget_overshoot_seconds": rec.get("wall_budget_overshoot_ns", 0) / 1e9,
                    "first_started_at_utc": rec.get("first_started_at_utc"),
                    "last_attempt_started_at_utc": rec.get("last_attempt_started_at_utc"),
                    "stop_detected_at_utc": rec.get("stop_detected_at_utc"),
                    "finished_at_utc": rec.get("finished_at_utc"),
                    "directions": rec.get("directions"), "assignments": rec.get("assignments"),
                    "candidate_intervals": rec.get("candidate_intervals"),
                    "peak_rss_bytes": rec.get("peak_rss_bytes"),
                    "stop_reason": rec.get("stop_reason"),
                    "certified_optimum_claimed": rec.get("certified_optimum_claimed", False),
                    "reference_cut": rec.get("reference_cut"),
                    "reference_status": rec.get("reference_status"),
                    "reference_quality_percent": rec.get("reference_quality_percent"),
                }
                rows.append(row)
                grouped[(item["name"], method)].append(row)

    summary = []
    for (graph, method), values in sorted(grouped.items()):
        cuts = [float(v["best_cut"]) for v in values]
        times = [float(v["algorithm_wall_seconds"]) for v in values if v["algorithm_wall_seconds"] is not None]
        cpu_times = [float(v["algorithm_cpu_seconds"]) for v in values if v["algorithm_cpu_seconds"] is not None]
        summary.append({
            "graph": graph, "method": method, "completed_seeds": len(values),
            "mean_best_cut": sum(cuts) / len(cuts), "best_cut": max(cuts),
            "median_algorithm_wall_seconds": sorted(times)[len(times)//2] if times else None,
            "median_algorithm_cpu_seconds": sorted(cpu_times)[len(cpu_times)//2] if cpu_times else None,
        })

    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    atomic_json(reports / "trajectory_summary.json", {
        "run_id": manifest["run_id"], "verification_status": verification["status"],
        "trajectory_rows": len(rows), "graph_method_summary": summary,
        "seed_ids": manifest["config"].get("seed_ids", []),
        "interpretation": (
            "Descriptive summaries only; inferential analysis is withheld unless the complete cohort is verified. "
            "Algorithm wall time is monotonic elapsed time and excludes JIT warmup, checkpoint I/O and resume downtime. "
            "Algorithm CPU time is process-wide CPU-seconds and includes all worker threads in this process; it excludes "
            "GPU execution and child processes. Per-iteration CPU/wall sums measure direct iteration intervals and may "
            "be lower than cumulative algorithm CPU/wall totals because inter-iteration orchestration is included only "
            "in cumulative totals. CPU and GPU times are not additive."
        ),
    })
    if rows:
        with (reports / "trajectories.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if summary:
        with (reports / "graph_method_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    return {"verification": verification, "trajectory_rows": len(rows), "summary_rows": len(summary),
            "report_directory": str(reports)}
