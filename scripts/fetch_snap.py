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
from hyperplane_sweep.benchmarks.persistence import atomic_json, atomic_replace, atomic_text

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
    manifest = CACHE / "download_manifest.json"
    prior = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"graphs":{}}
    records = []
    for row in selected:
        name, collection, matrix = row["name"], row["collection"], row["matrix"]
        target = CACHE / f"{name}.mtx"
        url = f"{BASE}/{collection}/{matrix}.tar.gz"
        archive_path = CACHE / f"{name}.tar.gz"
        frozen = prior["graphs"].get(name)
        if frozen and target.exists() and sha256(target) != frozen["raw_sha256"]:
            raise ValueError(f"{name}: previously frozen raw graph hash changed")
        if frozen and archive_path.exists() and frozen.get("archive_sha256") and sha256(archive_path) != frozen["archive_sha256"]:
            raise ValueError(f"{name}: previously frozen archive hash changed")
        if not target.exists():
            if not archive_path.exists():
                fd, tmp = tempfile.mkstemp(prefix=f"{name}-", suffix=".tar.gz.part", dir=CACHE)
                os.close(fd)
                try:
                    with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as destination:
                        shutil.copyfileobj(response, destination)
                        destination.flush()
                        os.fsync(destination.fileno())
                    if frozen and frozen.get("archive_sha256") and sha256(tmp) != frozen["archive_sha256"]:
                        raise ValueError(f"{name}: redownloaded archive hash differs from frozen source")
                    atomic_replace(tmp, archive_path)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
            try:
                with tarfile.open(archive_path, "r:gz") as archive:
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
                if frozen and sha256(part) != frozen["raw_sha256"]:
                    raise ValueError(f"{name}: extracted graph differs from frozen source")
                atomic_replace(part, target)
                atomic_text(CACHE / f"{name}.archive.sha256", sha256(archive_path) + "  " + url + "\n")
            finally:
                part = target.with_suffix(".mtx.part")
                if part.exists():
                    part.unlink()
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
        if frozen and any(record[k] != frozen[k] for k in ("raw_sha256", "canonical_graph_sha256", "n", "m")):
            raise ValueError(f"{name}: graph differs from frozen manifest")
        prior["graphs"][name] = record
        atomic_json(manifest, prior)
        records.append(record)
        print(f"{name}: n={graph.n} m={graph.m} sha256={record['raw_sha256']}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs", default="all", help="Comma-separated graph names or all")
    args = parser.parse_args()
    fetch([x.strip() for x in args.graphs.split(",")])
