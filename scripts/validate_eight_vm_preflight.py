"""Aggregate eight VM receipts and verify exact G-Set/SNAP worker shards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hyperplane_sweep.execution.preflight import (
    load_graph_names,
    load_preflight_records,
    validate_eight_vm_preflight,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--targets-json", default=None,
                        help="Optional JSON array of eight worker_index/runner_label/expected_machine_id objects; defaults to the labels in the receipts")
    parser.add_argument("--expected-source-sha", required=True)
    parser.add_argument("--campaign-id", default="experiment002")
    parser.add_argument("--publication-branch", default="main")
    parser.add_argument("--gset-registry", type=Path, default=Path("configs/datasets/gset.csv"))
    parser.add_argument("--snap-registry", type=Path, default=Path("configs/datasets/snap_dimacs10.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    targets = json.loads(args.targets_json) if args.targets_json else None
    records = load_preflight_records(args.directory)
    try:
        summary = validate_eight_vm_preflight(
            records,
            targets=targets,
            expected_source_sha=args.expected_source_sha,
            campaign_id=args.campaign_id,
            publication_branch=args.publication_branch,
            gset_names=load_graph_names(args.gset_registry),
            snap_names=load_graph_names(args.snap_registry),
        )
        result = summary
        exit_code = 0
    except Exception as exc:
        result = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "receipt_count": len(records),
            "worker_indices": sorted(
                int(item["worker_index"]) for item in records if item.get("worker_index") is not None
            ),
        }
        exit_code = 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
