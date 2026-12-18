"""Deterministic greedy coloring: independent vertices can update concurrently."""
import numpy as np
from numba import njit

@njit(cache=True)
def _color(ptr,idx):
    n=len(ptr)-1; colors=np.full(n,-1,np.int32); marks=np.full(n,-1,np.int32)
    for i in range(n):
        for k in range(ptr[i],ptr[i+1]):
            c=colors[idx[k]]
            if c>=0: marks[c]=i
        c=0
        while marks[c]==i: c+=1
        colors[i]=c
    return colors

def color_groups(graph):
    a=graph.adjacency; c=_color(a.indptr,a.indices)
    order=np.argsort(c,kind='stable'); counts=np.bincount(c)
    return np.split(order,np.cumsum(counts)[:-1])
