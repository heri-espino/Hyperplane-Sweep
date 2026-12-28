#!/usr/bin/env python3
"""Regenerate the repository SHA-256 manifest, excluding caches and the manifest itself."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "provenance" / "SHA256SUMS"
EXCLUDED_DIRS = {".git", ".venv", ".pytest_cache", "__pycache__"}
EXCLUDED_PREFIXES = ("data/cache/", "results/validation/")
EXCLUDED_NAMES = {"SHA256SUMS", ".DS_Store"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    rows = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == OUTPUT or path.name in EXCLUDED_NAMES:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if any(part in EXCLUDED_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if relative.startswith(EXCLUDED_PREFIXES):
            continue
        rows.append(f"{sha256(path)}  {relative}")
    OUTPUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} SHA-256 entries to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
