"""Download, audit and safely materialize the official native Biq Mac Max-Cut archive."""
import argparse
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

from hyperplane_sweep.benchmarks.biqmac import URL, audit_archive

CACHE = ROOT / "data/cache/biqmac"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    archive_path = CACHE / "mac_all.tar.gz"
    if not archive_path.exists():
        fd, tmp = tempfile.mkstemp(prefix="biqmac-", suffix=".tar.gz", dir=CACHE)
        os.close(fd)
        try:
            with urllib.request.urlopen(URL, timeout=120) as response, open(tmp, "wb") as destination:
                shutil.copyfileobj(response, destination)
            os.replace(tmp, archive_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    archive_hash = sha256(archive_path)
    catalog = audit_archive(archive_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        by_name = {}
        for member in archive:
            p = PurePosixPath(member.name)
            name = p.name
            if not member.isfile() or "Biq" in p.parts or name.endswith(".matlab"):
                continue
            if name == "pm1s_40.0" and member.size == 0:
                continue
            if name in by_name:
                raise ValueError(f"Duplicate native graph filename: {name}")
            by_name[name] = member
        for row in catalog:
            member = by_name[row["graph"]]
            stream = archive.extractfile(member)
            if stream is None:
                raise RuntimeError(f"Cannot read archive member {row['graph']}")
            raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Member checksum mismatch: {row['graph']}")
            target = CACHE / f"{row['graph']}.txt"
            part = target.with_suffix(target.suffix + ".part")
            part.write_bytes(raw)
            os.replace(part, target)
    manifest = {
        "schema_version": 1, "source_url": URL, "archive_sha256": archive_hash,
        "catalog_status": "audited_family_counts_and_native_parsing",
        "reference_status": "published_optimum_targets_pinned_in_repository_reference_registry",
        "reference_registry_path": "data/benchmarks/references/biqmac-reference-values.csv",
        "graphs": catalog,
    }
    (CACHE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"BiqMac: {len(catalog)} native graphs audited; archive SHA-256 {archive_hash}")
    return manifest


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    fetch()
