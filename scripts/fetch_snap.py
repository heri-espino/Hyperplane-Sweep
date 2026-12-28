"""Fetch and checksum selected SuiteSparse Matrix Collection SNAP/DIMACS10 graphs."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import sys
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hyperplane_sweep.graph import Graph

MANIFEST = ROOT / "configs/datasets/snap_dimacs10.csv"
CACHE = ROOT / "data/cache/snap_dimacs10"
BASE = "https://sparse.tamu.edu/MM"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(names=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = rows if names is None or names == ["all"] else [r for r in rows if r["name"] in names]
    missing = set(names or []) - {r["name"] for r in selected} if names and names != ["all"] else set()
    if missing:
        raise ValueError(f"Unknown SNAP/DIMACS10 graph(s): {sorted(missing)}")
    records = []
    for row in selected:
        name, collection, matrix = row["name"], row["collection"], row["matrix"]
        target = CACHE / f"{name}.mtx"
        if not target.exists():
            url = f"{BASE}/{collection}/{matrix}.tar.gz"
            fd, tmp = tempfile.mkstemp(prefix=f"{name}-", suffix=".tar.gz", dir=CACHE)
            os.close(fd)
            try:
                with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as destination:
                    shutil.copyfileobj(response, destination)
                with tarfile.open(tmp, "r:gz") as archive:
                    members = []
                    for member in archive.getmembers():
                        p = PurePosixPath(member.name)
                        if member.isfile() and p.suffix.lower() == ".mtx":
                            members.append(member)
                    preferred = [m for m in members if PurePosixPath(m.name).name == f"{matrix}.mtx"]
                    if len(preferred) == 1:
                        chosen = preferred[0]
                    else:
                        non_b = [m for m in members if not PurePosixPath(m.name).stem.endswith("_b")]
                        if len(non_b) != 1:
                            raise RuntimeError(f"Expected one primary MatrixMarket file in {url}; found {[m.name for m in members]}")
                        chosen = non_b[0]
                    stream = archive.extractfile(chosen)
                    if stream is None:
                        raise RuntimeError(f"Could not read MatrixMarket member for {name}")
                    part = target.with_suffix(".mtx.part")
                    with open(part, "wb") as destination:
                        shutil.copyfileobj(stream, destination)
                os.replace(part, target)
                (CACHE / f"{name}.archive.sha256").write_text(sha256(tmp) + "  " + url + "\n", encoding="utf-8")
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        graph = Graph.from_matrix_market(target)
        expected_n, expected_m = int(row["n"]), int(row["m"])
        if graph.n != expected_n or graph.m != expected_m:
            raise ValueError(f"{name}: parsed dimensions {(graph.n, graph.m)} != manifest {(expected_n, expected_m)}")
        archive_sidecar = CACHE / f"{name}.archive.sha256"
        archive_sha = archive_sidecar.read_text(encoding="utf-8").split()[0] if archive_sidecar.exists() else None
        record = {"name": name, "collection": collection, "matrix": matrix,
                  "raw_sha256": sha256(target), "archive_sha256": archive_sha,
                  "canonical_graph_sha256": graph.digest(),
                  "n": graph.n, "m": graph.m, "source_url": f"{BASE}/{collection}/{matrix}.tar.gz"}
        records.append(record)
        print(f"{name}: n={graph.n} m={graph.m} sha256={record['raw_sha256']}")
    manifest = CACHE / "download_manifest.json"
    prior = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"graphs": {}}
    prior["graphs"].update({r["name"]: r for r in records})
    manifest.write_text(json.dumps(prior, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs", default="all", help="Comma-separated graph names or all")
    args = parser.parse_args()
    fetch([x.strip() for x in args.graphs.split(",")])
