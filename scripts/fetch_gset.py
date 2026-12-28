"""Fetch selected pinned G-Set graph inputs; never fetch result artifacts."""
import argparse
import csv
import hashlib
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache/gset"
MANIFEST = ROOT / "configs/datasets/gset.csv"


def fetch(selection="all"):
    CACHE.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if selection == "all":
        selected = rows
    else:
        requested = [x.strip() for x in selection.split(",") if x.strip()]
        by_name = {r["name"].lower(): r for r in rows}
        by_id = {r["graph_id"]: r for r in rows}
        selected = []
        missing = []
        for value in requested:
            rec = by_name.get(value.lower()) or by_id.get(value)
            if rec is None:
                missing.append(value)
            elif rec not in selected:
                selected.append(rec)
        if missing:
            raise ValueError(f"Unknown G-Set graph(s): {missing}")
    for rec in selected:
        target = CACHE / (rec["name"] + ".txt")
        expected = rec["git_blob_sha1"]
        if len(expected) != 40:
            raise RuntimeError("Missing pinned hash: " + rec["name"])
        raw = target.read_bytes() if target.exists() else urllib.request.urlopen(rec["source_url"], timeout=60).read()
        digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if digest != expected:
            raise RuntimeError("Git blob hash mismatch: " + rec["name"])
        if not target.exists():
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, target)
        print(rec["name"], "sha256=" + hashlib.sha256(raw).hexdigest())
    return len(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", default="all", help="Comma-separated graph names/IDs or all")
    args = parser.parse_args()
    fetch(args.graphs)
