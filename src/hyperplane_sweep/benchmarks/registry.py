"""Dataset registry and strict graph loading for supported benchmark cohorts."""
from __future__ import annotations

import csv
import json
import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path

from ..graph import Graph
from .persistence import sha256

ROOT = Path(__file__).resolve().parents[3]
DATASET_IDS = {"gset": 1, "snap_dimacs10": 2, "biqmac": 3}


@dataclass(frozen=True)
class GraphRecord:
    benchmark: str
    dataset_id: int
    graph_id: int
    name: str
    path: str
    format: str
    reference_cut: float | None = None
    reference_status: str = "unverified"
    certified_optimum: float | None = None
    certificate_sha256: str | None = None
    source_url: str | None = None
    expected_n: int | None = None
    expected_m: int | None = None
    raw_sha256: str | None = None
    metadata: dict | None = None

    def to_dict(self):
        return asdict(self)


def _csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def list_graphs(benchmark, root=ROOT):
    root = Path(root)
    if benchmark == "gset":
        records = []
        for row in _csv(root / "configs/datasets/gset.csv"):
            name = row["name"]
            path = root / "data/cache/gset" / f"{name}.txt"
            records.append(GraphRecord(benchmark, 1, int(row["graph_id"]), name, path.relative_to(root).as_posix(), "gset",
                                       source_url=row["source_url"], raw_sha256=None,
                                       metadata={"git_blob_sha1": row.get("git_blob_sha1"), "status": row.get("status")}))
        return records
    if benchmark == "snap_dimacs10":
        records = []
        download_manifest = root / "data/cache/snap_dimacs10/download_manifest.json"
        downloaded = json.loads(download_manifest.read_text(encoding="utf-8")) if download_manifest.exists() else {"graphs": {}}
        for row in _csv(root / "configs/datasets/snap_dimacs10.csv"):
            name = row["name"]
            path = root / "data/cache/snap_dimacs10" / f"{name}.mtx"
            ref = float(row["reference_cut"]) if row.get("reference_cut") else None
            fetched = downloaded.get("graphs", {}).get(name, {})
            records.append(GraphRecord(benchmark, 2, int(row["graph_id"]), name, path.relative_to(root).as_posix(), "matrix_market",
                                       reference_cut=ref, reference_status="best_known_not_certified" if ref is not None else "unavailable",
                                       source_url=row.get("source_url"), expected_n=int(row["n"]), expected_m=int(row["m"]),
                                       raw_sha256=fetched.get("raw_sha256"),
                                       metadata={"collection": row["collection"], "matrix": row["matrix"], "eva_rank": int(row["eva_rank"]),
                                                 "canonical_graph_sha256": fetched.get("canonical_graph_sha256")}))
        return records
    if benchmark == "biqmac":
        manifest = root / "data/cache/biqmac/manifest.json"
        if not manifest.exists():
            raise FileNotFoundError("BiqMac catalog is not present. Run `hyperplane-sweep fetch --benchmark biqmac` first.")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        records = []
        for index, row in enumerate(sorted(data["graphs"], key=lambda x: x["graph"]), start=1):
            name = row["graph"]
            path = root / "data/cache/biqmac" / f"{name}.txt"
            records.append(GraphRecord(benchmark, 3, index, name, path.relative_to(root).as_posix(), "biqmac",
                                       reference_cut=None, reference_status="no_certified_reference_in_catalog",
                                       source_url=data.get("source_url"), expected_n=int(row["n"]),
                                       expected_m=int(row["nonzero_edges"]), raw_sha256=row.get("sha256"),
                                       metadata={k: v for k, v in row.items() if k not in ("graph", "n", "nonzero_edges", "sha256")}))
        return records
    raise ValueError(f"Unknown benchmark: {benchmark}")


def resolve_graphs(benchmark, selection, root=ROOT):
    records = list_graphs(benchmark, root)
    if selection == "all":
        return records
    requested = [x.strip() for x in selection.split(",") if x.strip()]
    by_name = {r.name.lower(): r for r in records}
    by_id = {str(r.graph_id): r for r in records}
    resolved = []
    missing = []
    for item in requested:
        rec = by_name.get(item.lower()) or by_id.get(item)
        if rec is None:
            missing.append(item)
        elif rec not in resolved:
            resolved.append(rec)
    if missing:
        raise ValueError(f"Unknown {benchmark} graph selection(s): {', '.join(missing)}")
    if not resolved:
        raise ValueError("No graphs selected")
    return resolved


def load_graph(record: GraphRecord):
    path = Path(record.path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Missing graph input: {path}. Fetch the dataset before running.")
    raw_sha = sha256(path)
    if record.raw_sha256 and raw_sha != record.raw_sha256:
        raise ValueError(f"Raw graph checksum mismatch for {record.name}")
    if record.format == "gset":
        expected_blob = (record.metadata or {}).get("git_blob_sha1")
        if expected_blob:
            raw = path.read_bytes()
            actual_blob = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
            if actual_blob != expected_blob:
                raise ValueError(f"Pinned G-Set Git blob SHA-1 mismatch for {record.name}")
        graph = Graph.from_gset(path)
    elif record.format == "matrix_market":
        graph = Graph.from_matrix_market(path)
    elif record.format == "biqmac":
        from .biqmac import parse
        graph, _ = parse(path.read_bytes())
    else:
        raise ValueError(f"Unsupported graph format: {record.format}")
    if record.expected_n is not None and graph.n != record.expected_n:
        raise ValueError(f"Vertex count mismatch for {record.name}: {graph.n} != {record.expected_n}")
    if record.expected_m is not None and graph.m != record.expected_m:
        raise ValueError(f"Edge count mismatch for {record.name}: {graph.m} != {record.expected_m}")
    return graph, raw_sha
