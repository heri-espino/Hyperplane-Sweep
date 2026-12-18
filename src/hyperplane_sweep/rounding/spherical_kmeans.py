import numpy as np
from .geometry import cluster_sums,unit,project
from ..objective import cut_weight

def lloyd_step(graph,y,labels,rng):
    s=cluster_sums(y,labels); centers=[]
    for k in (0,1):
        try: centers.append(unit(s[k]))
        except ValueError: centers.append(unit(y[int(rng.integers(len(y)))]))
    # argmax with first-index tie => label 0.
    x=(project(y,centers[1]-centers[0])>0).astype(np.uint8)
    return x,cut_weight(graph,x),np.array_equal(x,labels)
