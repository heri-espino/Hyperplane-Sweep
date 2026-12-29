"""Command-line interface for smoke tests and reproducible benchmark campaigns."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

import yaml
from ..eva import benchmark_rank
from .registry import ROOT, list_graphs
from .verification import verify_campaign
from .reporting import build_report
from ..provenance import collect_hardware


def _print(data):
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def _run_with_error(parser, operation):
    try:
        return operation()
    except (RuntimeError, MemoryError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


def _run_parser(sub):
    p = sub.add_parser("run", help="Run CUDA EVA followed by all six rounding methods for selected graphs; physical NVIDIA GPU required")
    p.add_argument("--benchmark", required=True, choices=["gset", "snap_dimacs10", "biqmac"])
    p.add_argument("--graphs", default="all", help="Comma-separated graph names/IDs or all")
    p.add_argument("--seeds", type=int, default=31, help="Number of paired rounding seeds, taking IDs 0..N-1 (default: 31)")
    p.add_argument("--seed-ids", help="Explicit comma-separated seed IDs from 0..30; overrides --seeds")
    p.add_argument("--master-seed", type=int, default=2026)
    p.add_argument("--threads", type=int, default=32, help="CPU worker threads for PHS candidate batches (default: 32)")
    p.add_argument("--storage", choices=["resident", "memmap"], default="resident")
    p.add_argument("--output-base", type=Path, default=Path("results"))
    p.add_argument("--run-dir", type=Path, help="Existing experiment directory for resume, or an explicit new directory")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fetch-missing", action="store_true", help="Download missing official graph inputs before execution")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--eva-checkpoint-seconds", type=float, default=300.0)
    p.add_argument("--rounding-checkpoint-rounds", "--rounding-checkpoint-iterations", dest="rounding_checkpoint_rounds", type=int, default=10, help="Checkpoint after this many native iterations")
    p.add_argument("--rounding-checkpoint-seconds", type=float, default=30.0)
    p.add_argument("--rounding-max-seconds", type=float, default=None, help="Override time-based stopping only for protocols that define a time budget; forbidden by G-Set/SNAP protocol")
    p.add_argument("--patience-iterations", type=int, default=None,
                   help="Stopping override (not allowed for the frozen G-Set/SNAP protocol)")
    p.add_argument("--patience-seconds", type=float, default=None,
                   help="Override G-Set/SNAP no-improvement elapsed-time patience (default: 60)")
    p.add_argument("--biqmac-max-seconds", type=float, default=None,
                   help="Override the BiqMac maximum active wall-clock time (default: 300 seconds)")
    p.add_argument("--monitor-interval-seconds", type=float, default=1.0)
    return p


def _worker_parser(sub):
    p = sub.add_parser("worker", help="Run a deterministic VM shard using mandatory CUDA EVA and publish each completed graph to GitHub")
    p.add_argument("--benchmark", required=True, choices=["gset", "snap_dimacs10", "biqmac"])
    p.add_argument("--graphs", default="all", help="Same selected graph set on all workers; default all")
    p.add_argument("--campaign-id", default="experiment001", help="Shared sequential campaign ID, e.g. experiment001")
    p.add_argument("--gset-integration", action="store_true", help="Approved descriptive G-Set trial layout")
    p.add_argument("--worker-id", default=None, help="Stable VM label; defaults to hostname")
    p.add_argument("--worker-index", type=int, default=0, help="Zero-based worker index (0..worker-count-1)")
    p.add_argument("--worker-count", type=int, default=8, help="Total number of statically assigned workers (default: 8)")
    p.add_argument("--reassign-graphs", help="Explicit subset to recover from a failed worker; must be within the campaign's --graphs selection")
    p.add_argument("--max-graphs", type=int, default=None, help="Maximum newly published graphs in this invocation")
    p.add_argument("--seeds", type=int, default=31)
    p.add_argument("--seed-ids", help="Explicit comma-separated IDs from 0..30")
    p.add_argument("--master-seed", type=int, default=2026)
    p.add_argument("--threads", type=int, default=32, help="CPU worker threads for PHS candidate batches (default: 32)")
    p.add_argument("--storage", choices=["resident", "memmap"], default="resident")
    p.add_argument("--local-root", type=Path, default=Path("runs"), help="Worker-local checkpoints and EVA factors; may be erased after publication")
    p.add_argument("--remote", default="origin")
    p.add_argument("--branch", default="main", help="GitHub branch receiving graph-level result commits")
    p.add_argument("--base-branch", default="main", help="Base branch if the publication branch does not yet exist")
    p.add_argument("--fetch-missing", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--eva-checkpoint-seconds", type=float, default=300.0)
    p.add_argument("--rounding-checkpoint-rounds", "--rounding-checkpoint-iterations", dest="rounding_checkpoint_rounds", type=int, default=10, help="Checkpoint after this many native iterations")
    p.add_argument("--rounding-checkpoint-seconds", type=float, default=30.0)
    p.add_argument("--rounding-max-seconds", type=float, default=None)
    p.add_argument("--patience-iterations", type=int, default=None,
                   help="Override G-Set/SNAP no-improvement iteration patience (default: 10)")
    p.add_argument("--patience-seconds", type=float, default=None,
                   help="Override G-Set/SNAP no-improvement elapsed-time patience (default: 60)")
    p.add_argument("--biqmac-max-seconds", type=float, default=None,
                   help="Override the BiqMac maximum active wall-clock time (default: 300 seconds)")
    p.add_argument("--monitor-interval-seconds", type=float, default=1.0)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="hyperplane-sweep", description="Reproducible weighted Max-Cut experiment runner (physical CUDA GPU required for production runs)")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = _run_parser(sub)
    worker_parser = _worker_parser(sub)

    remote_status = sub.add_parser("remote-status", help="Inspect graph completion markers on the shared GitHub branch")
    remote_status.add_argument("--benchmark", required=True, choices=["gset", "snap_dimacs10", "biqmac"])
    remote_status.add_argument("--campaign-id", default="experiment001")
    remote_status.add_argument("--graphs", default="all")
    remote_status.add_argument("--remote", default="origin")
    remote_status.add_argument("--branch", default="main")
    remote_status.add_argument("--base-branch", default="main")

    verify_published = sub.add_parser("verify-published", help="Verify a graph bundle from GitHub; optionally re-solve EVA and replay rounding")
    verify_published.add_argument("--benchmark", required=True, choices=["gset", "snap_dimacs10", "biqmac"])
    verify_published.add_argument("--campaign-id", default="experiment001")
    verify_published.add_argument("--gset-integration", action="store_true")
    verify_published.add_argument("--graph", required=True, help="One graph name or registry ID")
    verify_published.add_argument("--remote", default="origin")
    verify_published.add_argument("--branch", default="main")
    verify_published.add_argument("--base-branch", default="main")
    verify_published.add_argument("--local-root", type=Path, default=Path("verification-runs"))
    verify_published.add_argument("--output", type=Path)
    verify_published.add_argument("--recompute-eva", action="store_true", help="Re-solve EVA and compare its objective/factor identity")
    verify_published.add_argument("--replay", action="store_true", help="Re-solve EVA and replay all published rounding trajectories")
    verify_published.add_argument("--replay-seeds", help="Comma-separated seed IDs to replay; implies EVA recomputation")

    extend = sub.add_parser("extend-gset", help="Extend one completed G-Set graph in its existing GitHub directory")
    extend.add_argument("--graph", required=True, help="One G-Set graph, e.g. G1")
    extend.add_argument("--max-iterations", type=int, required=True, help="New cumulative iteration ceiling, never smaller than the parent")
    extend.add_argument("--patience", type=int, help="New non-GW patience, default: retain parent value")
    extend.add_argument("--reconstruct-legacy", action="store_true", help="Explicitly authorize one-time exact replay of v8 prefixes and EVA recovery if the factor is missing")
    extend.add_argument("--factor-file", type=Path, help="Optional original legacy EVA factor; SHA-256 must match")
    extend.add_argument("--local-root", type=Path, default=Path("runs"), help="Local staging root, or original worker run root")
    extend.add_argument("--remote", default="origin")
    extend.add_argument("--branch", default="main")
    extend.add_argument("--verify-only", dest="dry_run", action="store_true", help="Perform computation and verification, but do not publish a revision")

    fetch = sub.add_parser("fetch", help="Fetch and verify benchmark graph inputs")
    fetch.add_argument("--benchmark", required=True, choices=["gset", "snap_dimacs10", "biqmac"])
    fetch.add_argument("--graphs", default="all")

    listing = sub.add_parser("list", help="List graph IDs available in a benchmark manifest")
    listing.add_argument("--benchmark", required=True, choices=["gset", "snap_dimacs10", "biqmac"])

    for name in ("verify", "status", "report"):
        q = sub.add_parser(name, help=f"{name.capitalize()} an existing experiment")
        q.add_argument("--run-dir", type=Path, required=True)
        if name == "verify":
            q.add_argument("--replay", action="store_true", help="Deterministically replay every trajectory to its recorded round count")
            q.add_argument("--replay-seeds", help="Comma-separated seed IDs to replay; defaults to all seeds when --replay is set")

    hw = sub.add_parser("hardware", help="Capture a hardware inventory")
    hw.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    if args.command == "extend-gset":
        from ..execution.continuation import extend_gset_graph
        _print(_run_with_error(parser, lambda: extend_gset_graph(args)))
        return 0

    if args.command == "verify-published":
        from ..execution.remote_verification import verify_published_graph
        result = _run_with_error(parser, lambda: verify_published_graph(args))
        _print(result)
        return 0 if result["status"] == "passed" else 2

    if args.command == "worker":
        from ..execution.worker import run_worker
        result = _run_with_error(parser, lambda: run_worker(args))
        _print(result)
        return 0

    if args.command == "remote-status":
        from ..execution.worker import remote_campaign_status
        _print(remote_campaign_status(args))
        return 0

    if args.command == "run":
        if args.benchmark in ("gset", "snap_dimacs10") and any(
            getattr(args, name, None) is not None
            for name in ("patience_iterations", "patience_seconds", "rounding_max_seconds")
        ):
            raise ValueError(
                "G-Set/SNAP protocol fixes iteration-only stopping; stopping overrides require a new protocol and campaign ID."
            )
        if args.dry_run:
            from ..execution.campaign import PROTOCOL_PATH
            protocol = yaml.safe_load(PROTOCOL_PATH.read_text(encoding="utf-8"))
            protocol_starts = int(protocol["seed_policy"]["default_seed_count"])
            if args.seed_ids is not None:
                seed_ids = [int(x.strip()) for x in args.seed_ids.split(",") if x.strip()]
                if not seed_ids or len(seed_ids) != len(set(seed_ids)) or any(x < 0 or x >= protocol_starts for x in seed_ids):
                    parser.error(f"--seed-ids must be unique integers in 0..{protocol_starts - 1}")
            else:
                if args.seeds < 1 or args.seeds > protocol_starts:
                    parser.error(f"--seeds must be between 1 and {protocol_starts}; the default cohort is 0..{protocol_starts - 1}")
                seed_ids = list(range(args.seeds))
            try:
                records = list_graphs(args.benchmark)
                selected = records if args.graphs == "all" else [r for r in records if r.name.lower() in {x.lower() for x in args.graphs.split(",")} or str(r.graph_id) in args.graphs.split(",")]
                selected_names = [r.name for r in selected]
                graph_count = len(selected)
                catalog_note = None
            except FileNotFoundError:
                if args.benchmark != "biqmac" or args.graphs != "all":
                    raise
                selected_names = "all (178 expected; catalog not yet fetched)"
                graph_count = int(protocol["benchmarks"]["biqmac"]["graph_count"])
                catalog_note = "Fetch and audit the official BiqMac archive before execution."
            methods = protocol["rounding"]["methods"]
            _print({"status": protocol["status"], "benchmark": args.benchmark,
                    "selected_graphs": selected_names, "catalog_note": catalog_note, "graph_count": graph_count,
                    "seed_count": len(seed_ids), "seed_ids": seed_ids, "methods": methods,
                    "expected_trajectories": graph_count * len(seed_ids) * len(methods),
                    "master_seed": args.master_seed,
                    "required_eva_backend": "cuda",
                    "cpu_fallback": False,
                    "rounding_budget_seconds": (
                        args.biqmac_max_seconds if args.benchmark == "biqmac" and args.biqmac_max_seconds is not None
                        else args.rounding_max_seconds if args.benchmark != "biqmac" and args.rounding_max_seconds is not None
                        else protocol["rounding"][args.benchmark].get("max_wall_seconds")
                    ),
                    "rounding_workers": args.threads,
                    "rank_policy": "fixed 100" if args.benchmark == "snap_dimacs10" else "prescribed benchmark rank",
                    "stopping_policy": ({
                        "regime": protocol["rounding"][args.benchmark]["regime"],
                        "iteration_patience": protocol["rounding"][args.benchmark].get("iteration_patience"),
                        "gw_patience_enabled": protocol["rounding"][args.benchmark].get("gw_patience_enabled", True),
                        "patience_seconds": protocol["rounding"][args.benchmark].get("patience_seconds"),
                        "maximum_seconds": protocol["rounding"][args.benchmark].get("max_wall_seconds"),
                        "max_iterations": protocol["rounding"][args.benchmark]["max_iterations"],
                        "kmeans_nm": "stop_on_fixed_point",
                    } if args.benchmark != "biqmac" else {
                        "regime": "published_optimum_or_time_limit",
                        "published_optimum_target": "stop_only_this_method_seed_immediately_when_reached",
                        "published_reference_hit_is_not_certificate": True,
                        "reference_target_tolerance": protocol["rounding"]["biqmac"]["reference_target_tolerance"],
                        "maximum_seconds": args.biqmac_max_seconds if args.biqmac_max_seconds is not None else protocol["rounding"]["biqmac"]["max_wall_seconds"],
                        "max_iterations": protocol["rounding"]["biqmac"]["max_iterations"],
                        "kmeans_nm": "stop_on_fixed_point",
                    }),
                    "execution_enabled_by_dry_run": False})
            return 0
        from ..execution.campaign import run_campaign
        result = _run_with_error(parser, lambda: run_campaign(args))
        _print(result)
        return 0 if result["verification"] == "passed" else 2

    if args.command == "fetch":
        scripts = {"gset": ROOT / "scripts/fetch_gset.py",
                   "snap_dimacs10": ROOT / "scripts/fetch_snap.py",
                   "biqmac": ROOT / "scripts/fetch_biqmac.py"}
        cmd = [sys.executable, str(scripts[args.benchmark])]
        if args.benchmark in ("gset", "snap_dimacs10"):
            cmd += ["--graphs", args.graphs]
        subprocess.run(cmd, cwd=ROOT, check=True)
        return 0

    if args.command == "list":
        records = list_graphs(args.benchmark)
        _print([{"id": r.graph_id, "name": r.name, "path": r.path,
                 "available": (Path(r.path).is_file() if Path(r.path).is_absolute() else (ROOT / r.path).is_file()),
                 "path": r.path, "n": r.expected_n, "m": r.expected_m}
                for r in records])
        return 0

    if args.command == "verify":
        replay_seed_ids = None
        if args.replay or args.replay_seeds:
            campaign_manifest = json.loads((args.run_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
            available_seed_ids = campaign_manifest["config"]["seed_ids"]
            if args.replay_seeds:
                replay_seed_ids = [int(x.strip()) for x in args.replay_seeds.split(",") if x.strip()]
                if not replay_seed_ids or len(replay_seed_ids) != len(set(replay_seed_ids)) or not set(replay_seed_ids).issubset(set(available_seed_ids)):
                    parser.error("--replay-seeds must be unique IDs present in this campaign")
            elif args.replay:
                replay_seed_ids = list(available_seed_ids)
        result = verify_campaign(args.run_dir, replay_seed_ids=replay_seed_ids)
        _print(result)
        return 0 if result["status"] == "passed" else 2

    if args.command == "status":
        manifest = json.loads((args.run_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
        rows = []
        for item in manifest.get("graphs", []):
            coverage_path = args.run_dir / item["directory"] / "coverage.json"
            coverage = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.exists() else None
            rows.append({"graph": item["name"], "status": item.get("status", "pending"), "coverage": coverage})
        _print({"run_id": manifest.get("run_id"), "status": manifest.get("status"), "graphs": rows})
        return 0

    if args.command == "report":
        _print(build_report(args.run_dir))
        return 0

    if args.command == "hardware":
        data = collect_hardware()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _print(data)
        return 0
    return 2
