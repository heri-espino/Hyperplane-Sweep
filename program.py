"""Run selected G-Set/SNAP graphs with the frozen, full-cohort worker protocol."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAMPAIGNS = {"gset": "experiment002", "snap_dimacs10": "experiment001"}


def parse_args(argv=None):
    # Translate the convenient -G1 spelling before argparse sees it.
    tokens = list(sys.argv[1:] if argv is None else argv)
    tokens = [token[1:] if re.fullmatch(r"-[Gg]\d+", token) else token for token in tokens]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("graphs", nargs="*", help="G-Set names, e.g. -G1 -G2 or all")
    parser.add_argument("--snap", nargs="+", help="SNAP/DIMACS10 registry names or all")
    parser.add_argument("--dry-run", action="store_true", help="Print selection and fixed settings; no CUDA, downloads or publication")
    parser.add_argument("--list", action="store_true", help="List the available graph names")
    args = parser.parse_args(tokens)
    if args.snap is not None and args.graphs:
        parser.error("Select G-Set or SNAP, not both in the same invocation.")
    if args.list and (args.snap is not None or args.graphs):
        parser.error("--list does not take a graph selection.")
    if not args.list and not (args.snap or args.graphs):
        parser.error("Select graphs, for example -G1 -G2 or --snap amazon dblp.")
    return args


def configure_process():
    # Must happen before importing NumPy, Numba or the solver.
    os.environ["NUMBA_NUM_THREADS"] = "32"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CONDA_DLL_SEARCH_MODIFICATION_ENABLE"] = "1"
    sys.path.insert(0, str(ROOT / "src"))


def graph_plan(args):
    from hyperplane_sweep.benchmarks.registry import list_graphs, resolve_graphs
    from hyperplane_sweep.execution.campaign import _protocol_document

    protocol, _ = _protocol_document()
    if protocol["protocol_id"] != "hyperplane-sweep-protocol-v10":
        raise ValueError("Review program.py before running a different protocol.")
    benchmark = "snap_dimacs10" if args.snap is not None else "gset"
    selections = args.snap if args.snap is not None else args.graphs
    if any("," in token for token in selections):
        selections = [item.strip() for token in selections for item in token.split(",")]
    if any(not item for item in selections):
        raise ValueError("Empty graph name.")
    if "all" in selections and selections != ["all"]:
        raise ValueError("Use all alone, or specify individual graph names.")
    registry = list_graphs(benchmark)
    positions = {record.name: i for i, record in enumerate(registry)}
    records = resolve_graphs(benchmark, ",".join(selections))
    worker_count = int(protocol["execution"]["worker_count_default"])
    seed_policy = protocol["seed_policy"]
    seeds = list(range(seed_policy["seed_id_first"], seed_policy["seed_id_last"] + 1))
    assert worker_count == 8 and seeds == list(range(31))
    return {
        "benchmark": benchmark,
        "campaign_id": CAMPAIGNS[benchmark],
        "campaign_graphs": "all",
        "protocol_id": protocol["protocol_id"],
        "seed_ids": seeds,
        "master_seed": seed_policy["master_seed"],
        "methods": protocol["rounding"]["methods"],
        "threads": protocol["execution"]["rounding_workers_default"],
        "worker_count": worker_count,
        "publication_branch": protocol["publication"]["branch_default"],
        "required_eva_backend": "cuda",
        "trajectories_per_graph": len(seeds) * len(protocol["rounding"]["methods"]),
        "graphs": [
            {"name": r.name, "graph_id": r.graph_id,
             "worker_index": positions[r.name] % worker_count,
             "worker_id": f"graph-{r.graph_id:03d}"}
            for r in records
        ],
    }


def run_plan(plan):
    from hyperplane_sweep.execution.campaign import CampaignLock, _validate_cpu_workers
    from hyperplane_sweep.execution.preflight import _worker_args, _expose_standard_nvidia_smi_path
    from hyperplane_sweep.execution.worker import run_worker
    from hyperplane_sweep.eva.backend_selection import require_physical_cuda
    from hyperplane_sweep.provenance import collect_hardware

    prefix = os.environ.get("CONDA_PREFIX")
    if os.name == "nt":
        if not prefix or Path(prefix).name.casefold() != "hyperplane-sweep" or Path(sys.prefix).resolve() != Path(prefix).resolve():
            raise RuntimeError("Activate the existing hyperplane-sweep Conda environment first.")
        if not os.environ.get("LOCALAPPDATA"):
            raise RuntimeError("LOCALAPPDATA is required for persistent Windows checkpoints.")
    _validate_cpu_workers(plan["threads"])
    _expose_standard_nvidia_smi_path()
    require_physical_cuda()
    hardware = collect_hardware()
    if not hardware.get("gpu", {}).get("nvidia_smi") or hardware.get("gpu", {}).get("cuda_runtime", {}).get("available") is not True:
        raise RuntimeError("Missing physical GPU/driver/runtime inventory.")
    if os.name == "nt" and hardware.get("clock", {}).get("ntp_sync_status") != "synchronized":
        raise RuntimeError("Windows time synchronization is required.")
    local_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Hyperplane-Sweep" / "runs"
    local_root.mkdir(parents=True, exist_ok=True)
    # One graph at a time per VM; do not launch overlapping manual processes.
    with CampaignLock(local_root):
        for graph in plan["graphs"]:
            args = _worker_args(plan["benchmark"], graph["worker_index"], plan["campaign_id"],
                                plan["publication_branch"], "main", graph["worker_id"])
            args.reassign_graphs = graph["name"]
            args.local_root = local_root
            args.fetch_missing = True
            args.dry_run = False
            print(f"Starting {plan['benchmark']} / {graph['name']} (186 trajectories)", flush=True)
            result = run_worker(args)
            if result.get("status") != "complete":
                raise RuntimeError(f"Graph did not complete remote verification: {graph['name']}")
            print(json.dumps(result, indent=2), flush=True)


def main(argv=None):
    args = parse_args(argv)
    configure_process()
    if args.list:
        from hyperplane_sweep.benchmarks.registry import list_graphs
        for benchmark in CAMPAIGNS:
            print(benchmark + ": " + ", ".join(r.name for r in list_graphs(benchmark)))
        return 0
    plan = graph_plan(args)
    print(json.dumps(plan, indent=2), flush=True)
    if not args.dry_run:
        run_plan(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
