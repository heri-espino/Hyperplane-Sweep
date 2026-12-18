"""Fingerprint all package source; independent of absolute installation path."""
from pathlib import Path
import hashlib

def source_fingerprint():
    root=Path(__file__).resolve().parents[1]; h=hashlib.sha256()
    for p in sorted(root.rglob('*.py')):
        h.update(p.relative_to(root).as_posix().encode()+b'\0');h.update(p.read_bytes());h.update(b'\0')
    return h.hexdigest()
