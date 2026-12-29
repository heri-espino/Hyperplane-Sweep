"""Validate all eight VM preflight receipts and exact G-Set/SNAP graph shards."""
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
    parser.add_argument("--expected-source-sha", required=True)
    parser.add_argument("--campaign-id", default="experiment001")
    parser.add_argument("--publication-branch", required=True)
    parser.add_argument("--gset-registry", type=Path, default=Path("configs/datasets/gset.csv"))
    parser.add_argument("--snap-registry", type=Path, default=Path("configs/datasets/snap_dimacs10.csv"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    summary = validate_eight_vm_preflight(
        load_preflight_records(args.directory),
        expected_source_sha=args.expected_source_sha,
        campaign_id=args.campaign_id,
        publication_branch=args.publication_branch,
        gset_names=load_graph_names(args.gset_registry),
        snap_names=load_graph_names(args.snap_registry),
        worker_count=args.workers,
    )
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
