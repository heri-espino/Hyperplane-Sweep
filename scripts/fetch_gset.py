"""Fetch pinned legacy graph inputs, not results. Fail closed on digest mismatch."""
import csv,hashlib,urllib.request,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
cache=ROOT/'data/cache/gset';cache.mkdir(parents=True,exist_ok=True)
for rec in csv.DictReader((ROOT/'configs/datasets/gset.csv').open()):
    target=cache/(rec['name']+'.txt'); expected=rec['git_blob_sha1']
    if len(expected)!=40: raise RuntimeError('Missing pinned hash: '+rec['name'])
    raw=target.read_bytes() if target.exists() else urllib.request.urlopen(rec['source_url'],timeout=60).read()
    digest=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    if digest!=expected: raise RuntimeError('Git blob hash mismatch: '+rec['name'])
    tmp=target.with_suffix('.tmp');tmp.write_bytes(raw);os.replace(tmp,target)
    print(rec['name'],hashlib.sha256(raw).hexdigest())
