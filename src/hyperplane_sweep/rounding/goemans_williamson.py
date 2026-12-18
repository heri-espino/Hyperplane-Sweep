import numpy as np
from .geometry import unit,project
from ..objective import cut_weight

def propose(graph,y,z):
    r=unit(z); x=(project(y,r)>0).astype(np.uint8)
    return r,x,cut_weight(graph,x)
