"""Dataset registry and strict graph/reference loading for supported benchmark cohorts."""
from __future__ import annotations
import csv, json, hashlib, math
from dataclasses import dataclass, asdict
from pathlib import Path
from ..graph import Graph
from .persistence import sha256

ROOT = Path(__file__).resolve().parents[3]
DATASET_IDS = {"gset": 1, "snap_dimacs10": 2, "biqmac": 3}
REFERENCE_DIR = "data/benchmarks/references"
REFERENCE_FILES = {"gset":"gset-reference-values.csv","snap_dimacs10":"snap-eva-table3-reference.csv","biqmac":"biqmac-reference-values.csv"}
REFERENCE_COUNTS = {"gset":71,"snap_dimacs10":15,"biqmac":178}
GSET_REFERENCE_SOURCE = "https://github.com/heri-espino/maxkcut/blob/main/papers/applied-soft-computing/supplementary/gset-reference-values.csv"
SNAP_REFERENCE_SOURCE = "https://github.com/heri-espino/maxkcut/blob/main/papers/applied-soft-computing/supplementary/snap-eva-table3-reference.csv"
BIQMAC_REFERENCE_SOURCE = "https://biqmac.aau.at/biqmaclib.pdf"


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
    reference_basis: str | None = None
    reference_source_url: str | None = None
    reference_table: str | None = None
    stop_on_reference_optimum: bool = False
    reference_tolerance: float = 1e-6
    reference_registry_path: str | None = None
    reference_registry_sha256: str | None = None

    def to_dict(self):
        return asdict(self)


def _csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_reference_rows(root, benchmark):
    path = Path(root) / REFERENCE_DIR / REFERENCE_FILES[benchmark]
    if not path.is_file():
        raise FileNotFoundError(f"Required {benchmark} reference registry is missing: {path}")
    rows = _csv(path)
    if len(rows) != REFERENCE_COUNTS[benchmark]:
        raise ValueError(f"{benchmark} reference registry has {len(rows)} rows; expected {REFERENCE_COUNTS[benchmark]}")
    by_name = {}
    for row in rows:
        name = row.get("graph", "").strip()
        if not name or name in by_name:
            raise ValueError(f"Empty or duplicate graph in reference registry: {name!r}")
        by_name[name] = row
    return by_name, path, sha256(path)


def _optional_float(value):
    value = "" if value is None else str(value).strip()
    return float(value) if value else None


def list_graphs(benchmark, root=ROOT):
    root = Path(root)
    if benchmark == "gset":
        refs, ref_path, ref_sha = _load_reference_rows(root, benchmark)
        rows = _csv(root / "configs/datasets/gset.csv")
        if {r["name"] for r in rows} != set(refs):
            raise ValueError("G-Set dataset and reference registries do not cover the same graph names")
        return [GraphRecord(
            benchmark, 1, int(row["graph_id"]), row["name"],
            (root / "data/cache/gset" / f'{row["name"]}.txt').relative_to(root).as_posix(),
            "gset", reference_cut=_optional_float(refs[row["name"]].get("reference_cut")),
            reference_status=refs[row["name"]].get("certification") or "unavailable",
            source_url=row["source_url"],
            metadata={"git_blob_sha1":row.get("git_blob_sha1"),"status":row.get("status")},
            reference_basis=refs[row["name"]].get("reference_basis") or refs[row["name"]].get("original_reference_basis"),
            reference_source_url=GSET_REFERENCE_SOURCE,
            reference_table=refs[row["name"]].get("reference_basis") or "historical G-Set reference registry",
            stop_on_reference_optimum=False, reference_tolerance=1e-6,
            reference_registry_path=ref_path.relative_to(root).as_posix(),
            reference_registry_sha256=ref_sha,
        ) for row in rows]

    if benchmark == "snap_dimacs10":
        refs, ref_path, ref_sha = _load_reference_rows(root, benchmark)
        rows = _csv(root / "configs/datasets/snap_dimacs10.csv")
        if {r["name"] for r in rows} != set(refs):
            raise ValueError("SNAP dataset and reference registries do not cover the same graph names")
        manifest_path = root / "data/cache/snap_dimacs10/download_manifest.json"
        downloaded = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"graphs":{}}
        records=[]
        for row in rows:
            ref=refs[row["name"]]
            value=_optional_float(ref.get("reference"))
            verified=value is not None and ref.get("status")=="verified"
            rank=_optional_float(ref.get("reference_rank"))
            basis=(f"Applied Soft Computing Table 3; EVA rank {int(rank)} ({ref.get('reference_method')})"
                   if verified and rank is not None else ref.get("status") or "unavailable")
            fetched=downloaded.get("graphs",{}).get(row["name"],{})
            records.append(GraphRecord(
                benchmark,2,int(row["graph_id"]),row["name"],
                (root/"data/cache/snap_dimacs10"/f'{row["name"]}.mtx').relative_to(root).as_posix(),
                "matrix_market",reference_cut=value,
                reference_status="published_eva_baseline" if verified else "unavailable",
                source_url=row.get("source_url"),expected_n=int(row["n"]),expected_m=int(row["m"]),
                raw_sha256=fetched.get("raw_sha256"),
                metadata={"collection":row["collection"],"matrix":row["matrix"],"eva_rank":int(row["eva_rank"]),
                          "canonical_graph_sha256":fetched.get("canonical_graph_sha256"),
                          "archive_sha256":fetched.get("archive_sha256"),
                          "reference_rank":int(rank) if rank is not None else None,"reference_method":ref.get("reference_method")},
                reference_basis=basis,reference_source_url=SNAP_REFERENCE_SOURCE,
                reference_table="Applied Soft Computing Table 3",
                stop_on_reference_optimum=False,reference_tolerance=1e-6,
                reference_registry_path=ref_path.relative_to(root).as_posix(),
                reference_registry_sha256=ref_sha,
            ))
        return records

    if benchmark == "biqmac":
        refs,ref_path,ref_sha=_load_reference_rows(root,benchmark)
        manifest_path=root/"data/cache/biqmac/manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("BiqMac catalog is not present. Run hyperplane-sweep fetch --benchmark biqmac first.")
        data=json.loads(manifest_path.read_text(encoding="utf-8"))
        graph_rows=data.get("graphs",[])
        if len(graph_rows)!=178:
            raise ValueError("BiqMac archive must contain exactly 178 native Max-Cut instances")
        names={r["graph"] for r in graph_rows}
        if names!=set(refs):
            raise ValueError(f"BiqMac graph/reference name mismatch; missing={sorted(names-set(refs))[:10]}, extra={sorted(set(refs)-names)[:10]}")
        records=[]
        for index,row in enumerate(sorted(graph_rows,key=lambda x:x["graph"]),start=1):
            name=row["graph"]; ref=refs[name]
            if int(ref["vertices"])!=int(row["n"]):
                raise ValueError(f"BiqMac reference vertex mismatch for {name}: {ref['vertices']} != {row['n']}")
            if ref["family"]!=row["family"]:
                raise ValueError(f"BiqMac reference family mismatch for {name}: {ref['family']} != {row['family']}")
            if ref["reference_status"]!="published_optimum" or ref["stop_on_reference_optimum"].strip().lower()!="true":
                raise ValueError(f"BiqMac reference is not eligible for published-optimum stopping: {name}")
            if ref.get("objective_convention") != "sum of edge weights crossing the cut":
                raise ValueError(f"Unsupported BiqMac objective convention for {name}: {ref.get('objective_convention')}")
            if not ref.get("reference_basis") or not ref.get("source_url") or not ref.get("source_table"):
                raise ValueError(f"BiqMac reference provenance is incomplete for {name}")
            reference_value = float(ref["reference_cut"])
            tolerance = float(ref.get("reference_tolerance") or 1e-6)
            if not math.isfinite(reference_value) or not math.isfinite(tolerance) or tolerance <= 0:
                raise ValueError(f"Invalid BiqMac published optimum or tolerance for {name}")
            if not str(ref["source_url"]).startswith("https://biqmac.aau.at/"):
                raise ValueError(f"Unexpected BiqMac reference source URL for {name}")
            records.append(GraphRecord(
                benchmark,3,index,name,(root/"data/cache/biqmac"/f"{name}.txt").relative_to(root).as_posix(),
                "biqmac",reference_cut=reference_value,reference_status="published_optimum",
                source_url=data.get("source_url"),expected_n=int(row["n"]),expected_m=int(row["nonzero_edges"]),
                raw_sha256=row.get("sha256"),
                metadata={k:v for k,v in row.items() if k not in ("graph","n","nonzero_edges","sha256")},
                reference_basis=ref["reference_basis"],reference_source_url=ref["source_url"] or BIQMAC_REFERENCE_SOURCE,
                reference_table=ref["source_table"],stop_on_reference_optimum=True,
                reference_tolerance=tolerance,
                reference_registry_path=ref_path.relative_to(root).as_posix(),
                reference_registry_sha256=ref_sha,
            ))
        return records
    raise ValueError(f"Unknown benchmark: {benchmark}")


def resolve_graphs(benchmark, selection, root=ROOT):
    records=list_graphs(benchmark,root)
    if selection=="all": return records
    requested=[x.strip() for x in selection.split(",") if x.strip()]
    by_name={r.name.lower():r for r in records}; by_id={str(r.graph_id):r for r in records}
    resolved=[]; missing=[]
    for item in requested:
        rec=by_name.get(item.lower()) or by_id.get(item)
        if rec is None: missing.append(item)
        elif rec not in resolved: resolved.append(rec)
    if missing: raise ValueError(f"Unknown {benchmark} graph selection(s): {', '.join(missing)}")
    if not resolved: raise ValueError("No graphs selected")
    return resolved


def load_graph(record: GraphRecord):
    path=Path(record.path)
    if not path.is_absolute(): path=ROOT/path
    if not path.is_file(): raise FileNotFoundError(f"Missing graph input: {path}. Fetch the dataset before running.")
    raw_sha=sha256(path)
    if record.raw_sha256 and raw_sha!=record.raw_sha256: raise ValueError(f"Raw graph checksum mismatch for {record.name}")
    if record.format=="gset":
        expected_blob=(record.metadata or {}).get("git_blob_sha1")
        if expected_blob:
            raw=path.read_bytes()
            actual_blob=hashlib.sha1(f"blob {len(raw)}\0".encode("ascii")+raw).hexdigest()
            if actual_blob!=expected_blob: raise ValueError(f"Pinned G-Set Git blob SHA-1 mismatch for {record.name}")
        graph=Graph.from_gset(path)
    elif record.format=="matrix_market": graph=Graph.from_matrix_market(path)
    elif record.format=="biqmac":
        from .biqmac import parse
        graph,_=parse(path.read_bytes())
    else: raise ValueError(f"Unsupported graph format: {record.format}")
    if record.expected_n is not None and graph.n!=record.expected_n: raise ValueError(f"Vertex count mismatch for {record.name}: {graph.n} != {record.expected_n}")
    if record.expected_m is not None and graph.m!=record.expected_m: raise ValueError(f"Edge count mismatch for {record.name}: {graph.m} != {record.expected_m}")
    return graph,raw_sha
