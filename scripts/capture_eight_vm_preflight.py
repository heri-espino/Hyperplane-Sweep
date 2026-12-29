"""Capture one Windows runner's eight-VM campaign preflight; no graph solve."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hyperplane_sweep.execution.preflight import capture_worker_preflight


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--campaign-id", default="experiment001")
    parser.add_argument("--publication-branch", required=True)
    parser.add_argument("--base-branch", required=True)
    parser.add_argument("--expected-source-sha")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    record = capture_worker_preflight(
        worker_index=args.worker_index,
        campaign_id=args.campaign_id,
        publication_branch=args.publication_branch,
        base_branch=args.base_branch,
        expected_source_sha=args.expected_source_sha,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2, sort_keys=True))
    return 1 if record["preflight_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
