"""Retrieve the immutable reference denominator table and verify Git blob SHA."""
from pathlib import Path
import hashlib,urllib.request
root=Path(__file__).resolve().parents[1]
url='https://raw.githubusercontent.com/heri-espino/maxkcut/abc0a8cbf9729ff58c26b88cb859e2530c19257a/papers/applied-soft-computing/supplementary/gset-reference-values.csv'
raw=urllib.request.urlopen(url,timeout=60).read()
assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()=='fc85ae7ac58cb36b59d0176c9cc8b158a8d750fd'
p=root/'data/cache/gset-reference-values.csv';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
print(p,hashlib.sha256(raw).hexdigest())
