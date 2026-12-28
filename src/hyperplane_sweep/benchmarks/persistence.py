"""Atomic small artifacts and content hashes."""
import json, hashlib, os, tempfile
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import numpy as np

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_json(path,data):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.')
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:
            json.dump(data,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def atomic_text(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_npz(path,**arrays):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.')
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def atomic_npy(path, array):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".npy")
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, np.asarray(array), allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_rounding_checkpoint(folder, state, identity):
    """Use two immutable slots; the receipt commits the newly written slot last."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = root / "resume.json"
    current_slot = json.loads(receipt_path.read_text(encoding="utf-8"))["slot"] if receipt_path.exists() else 1
    slot = 1 - int(current_slot)
    arrays = {
        "r": np.asarray(state["r"]),
        "x": np.asarray(state["x"], dtype=np.uint8),
        "current": np.asarray(state["current"], dtype=np.uint8),
    }
    arrays.update({f"trace_{k}": np.asarray(v) for k, v in state["traces"].items()})
    array_path = root / f"resume-{slot}.npz"
    atomic_npz(array_path, **arrays)
    scalar = {k: v for k, v in state.items() if k not in ("r", "x", "current", "traces")}
    atomic_json(receipt_path, {
        "slot": slot, "identity": identity, "state": scalar,
        "arrays_sha256": sha256(array_path),
    })


def load_rounding_checkpoint(folder, identity):
    root = Path(folder)
    meta = json.loads((root / "resume.json").read_text(encoding="utf-8"))
    if meta.get("identity") != identity:
        raise ValueError("Rounding checkpoint identity mismatch")
    array_path = root / f"resume-{meta['slot']}.npz"
    if sha256(array_path) != meta.get("arrays_sha256"):
        raise ValueError("Rounding checkpoint checksum mismatch")
    with np.load(array_path, allow_pickle=False) as z:
        state = dict(meta["state"])
        state["r"] = z["r"].copy()
        state["x"] = z["x"].copy()
        state["current"] = z["current"].copy()
        state["traces"] = {k[6:]: z[k].tolist() for k in z.files if k.startswith("trace_")}
    return state


def build_artifact_manifest(run_dir):
    """Inventory immutable raw artifacts with byte sizes and SHA-256 hashes.

    Derived reports and mutable campaign/verification summaries are omitted so
    they can be regenerated without invalidating the evidence manifest.
    """
    root = Path(run_dir)
    excluded_names = {
        "artifact_manifest.json", "verification.json", "experiment_manifest.json",
        "experiment_manifest.sha256", ".campaign.lock",
    }
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if path.name in excluded_names or rel.startswith("reports/"):
            continue
        if path.name.endswith((".tmp", ".partial")) or ".tmp." in path.name:
            continue
        entries.append({
            "path": rel,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    manifest = {
        "schema_version": 1,
        "algorithm": "SHA-256",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "excluded_mutable_or_derived": sorted(excluded_names | {"reports/"}),
        "artifact_count": len(entries),
        "total_size_bytes": sum(item["size_bytes"] for item in entries),
        "artifacts": entries,
    }
    atomic_json(root / "artifact_manifest.json", manifest)
    return manifest
