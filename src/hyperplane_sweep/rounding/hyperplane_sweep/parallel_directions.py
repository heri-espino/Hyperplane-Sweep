"""Bounded-memory parallel candidates sharing a single incumbent.
Do not update the incumbent between chunks. Earliest strict winner on ties.
"""
from concurrent.futures import ThreadPoolExecutor
from ..geometry import project,tangent
from .arc_search import sweep

def batch(graph,y,r,x,best,proposals,workers=1):
    aa=project(y,r)
    def evaluate(z): return sweep(graph,y,r,tangent(r,z),x,best,aa)
    winner=(r,x,best); intervals=0; invalid=0; scores=[]
    # Bounded futures/results: never materialize all 96 length-n partitions.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0,len(proposals),workers):
            for rr,xx,v,iv,ok in pool.map(evaluate,proposals[offset:offset+workers]):
                intervals+=iv;invalid+=int(not ok);scores.append(v)
                if v>winner[2]+1e-8: winner=(rr,xx,v)
    return (*winner,intervals,invalid,scores)
