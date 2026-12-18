"""Native Mac archive audit, no extraction of untrusted paths."""
import hashlib,tarfile,re
from pathlib import PurePosixPath
from collections import Counter
import numpy as np
from ..graph import Graph
FAMILIES={'g05':30,'pm1s':20,'pm1d':20,'wd':30,'pwd':30,'t2g':9,'t3g':9,'ising2.5':15,'ising3.0':15}
URL='https://biqmac.aau.at/library/tar_files/mac_all.tar.gz'
def family(name):
    for f in ('ising2.5','ising3.0','pm1s','pm1d','g05','t2g','t3g'):
        if name.startswith(f): return f
    if re.match(r'pw(?:01|05|09)',name): return 'pwd'
    if re.match(r'w(?:01|05|09)',name): return 'wd'
    raise ValueError('Unrecognized native graph: '+name)
def parse(raw):
    lines=raw.decode('ascii').splitlines(); n,m=map(int,lines[0].split()); a=np.array([list(map(float,l.split())) for l in lines[1:] if l.strip()]).reshape(-1,3)
    if len(a)!=m or not np.isfinite(a).all() or not np.all(a[:,:2]==np.floor(a[:,:2])): raise ValueError('Invalid native graph')
    return Graph.from_edges(n,a[:,0].astype(int)-1,a[:,1].astype(int)-1,a[:,2]),m

def audit_archive(path):
    records=[]; seen=set()
    with tarfile.open(path,'r:gz') as t:
        for member in t:
            p=PurePosixPath(member.name); name=p.name
            if not member.isfile() or 'Biq' in p.parts or name.endswith('.matlab'): continue
            if name=='pm1s_40.0' and member.size==0: continue
            raw=t.extractfile(member).read(); f=family(name)
            if name in seen: raise ValueError('Duplicate graph name')
            seen.add(name); g,m=parse(raw); records.append(dict(graph=name,family=f,n=g.n,input_edges=m,nonzero_edges=g.m,sha256=hashlib.sha256(raw).hexdigest(),graph_sha256=g.digest()))
    if Counter(r['family'] for r in records)!=FAMILIES: raise ValueError('Unexpected official family coverage')
    return sorted(records,key=lambda r:r['graph'])
