"""Materialize the already-pinned legacy G-Set inputs, never old results."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LEGACY_SHA = "a7fbce621ef440f19b0f0a77eb07e7dce95d71e0"
SOURCE = "https://raw.githubusercontent.com/heri-espino/maxkcut/" + LEGACY_SHA + "/data/"


def materialize(root):
    root = Path(root).resolve()
    with (root / "configs/datasets/gset.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [r["name"] for r in rows]
    if len(rows) != 71 or len(set(names)) != 71 or any(not re.fullmatch(r"G[1-9]\d*", n) for n in names):
        raise ValueError("Expected the frozen 71-instance G-Set registry")
    dest = root / "data/cache/gset"
    dest.mkdir(parents=True, exist_ok=True)

    def copy(row):
        name = row["name"]
        path = dest / (name + ".txt")
        if path.exists():
            raw = path.read_bytes()
        else:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(SOURCE + path.name, timeout=60) as response:
                        raw = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        blob = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        if blob != row["git_blob_sha1"]:
            raise ValueError(f"Pinned Git blob mismatch: {name}")
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            tmp.replace(path)
        return {"name": name, "path": path.relative_to(root).as_posix(),
                "bytes": len(raw), "git_blob_sha1": blob,
                "sha256": hashlib.sha256(raw).hexdigest()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(copy, rows))
    manifest = {"source_repository": "heri-espino/maxkcut", "source_commit": LEGACY_SHA,
                "graph_count": len(records), "total_bytes": sum(r["bytes"] for r in records),
                "graphs": records}
    manifest_path = root / "data/gset-inputs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    attr = root / ".gitattributes"
    content = attr.read_text(encoding="utf-8")
    rule = "data/cache/gset/*.txt -text -filter"
    if rule not in content.splitlines():
        attr.write_text(content.rstrip() + "\n" + rule + "\n", encoding="utf-8", newline="\n")
    # Keep the existing runtime paths to avoid changing graph identity, registry,
    # download logic, or numerical code. Only these 71 raw files are tracked.
    readme = root / "data/README.md"
    content = readme.read_text(encoding="utf-8")
    marker = "## Bundled G-Set inputs"
    if marker not in content:
        content = content.replace("Raw benchmark data are intentionally not bundled in the source archive.", "G-Set inputs are bundled; other benchmark caches remain external.")
        content = content.replace("Download to \`data/cache/\` (ignored).", "The G-Set subset of \`data/cache/\` is tracked; other caches are ignored.")
        content += "\n" + marker + "\n\nAll 71 original raw G-Set files are committed byte-for-byte under \`data/cache/gset/\`, the existing runtime path. See \`data/gset-inputs.json\` for source commit, Git blob SHA-1 and raw SHA-256. Git line-ending conversion is disabled for these inputs. No new download is required for a complete checkout. All other caches remain ignored; do not commit large SNAP archives or historical results as ordinary Git blobs. This is input migration only, not a numerical run.\n"
        readme.write_text(content, encoding="utf-8", newline="\n")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    git("add", "--", ".gitattributes", "data/README.md", "data/gset-inputs.json")
    git("add", "-f", "--", *[r["path"] for r in records])
    for rec in records:
        actual = git("rev-parse", ":" + rec["path"])
        if actual != rec["git_blob_sha1"]:
            raise ValueError(f"Staged bytes changed: {rec['path']}")
    print(f"Verified and staged {len(records)} graphs, {manifest['total_bytes']} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    materialize(parser.parse_args().root)
