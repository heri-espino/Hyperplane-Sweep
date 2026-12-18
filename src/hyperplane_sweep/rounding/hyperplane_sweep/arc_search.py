"""Adapted grouped-event signed sweep from E038 (legacy blob 59aaf9b...).
Searches open intervals, not special zero-measure event-boundary partitions.
Every reconstructed candidate is independently scored; unsafe reconstruction
falls back to the incumbent. This is an adaptation, not byte-identical replay.
"""
import numpy as np
from numba import njit
from ...objective import score_csr,cut_weight
from ..geometry import unit,project

@njit(cache=True,nogil=True)
def arc(ptr,idx,w,a,b):
    n=len(a)
    first=np.empty(n,np.uint8);angles=np.empty(n,np.float64)
    vertices=np.empty(n,np.int64);count=0
    for i in range(n):
        if b[i]==0:
            first[i]=a[i]>0
        else:
            first[i]=b[i]<0
            angles[count]=np.arctan(-a[i]/b[i]);vertices[count]=i;count+=1
    order=np.argsort(angles[:count],kind='mergesort')
    spins=1.-2.*first.astype(np.float64)
    gains=np.empty(n,np.float64)
    for i in range(n):
        h=0.
        for e in range(ptr[i],ptr[i+1]):h+=w[e]*spins[idx[e]]
        gains[i]=spins[i]*h
    value=score_csr(ptr,idx,w,first);best=value;prefix=0;t=0;distinct=0
    while t<count:
        angle=angles[order[t]];distinct+=1
        while t<count and angles[order[t]]==angle:
            i=vertices[order[t]];g=gains[i];value+=g
            for e in range(ptr[i],ptr[i+1]):
                j=idx[e];gains[j]-=2.*w[e]*spins[i]*spins[j]
            spins[i]=-spins[i];gains[i]=-g;t+=1
        if value>best+1e-8:best=value;prefix=t
    for k in range(prefix):first[vertices[order[k]]]^=1
    lo=angles[order[prefix-1]] if prefix else -np.pi/2
    hi=angles[order[prefix]] if prefix<count else np.pi/2
    return .5*lo+.5*hi,first,best,distinct+1

def sweep(graph,y,r,v,baseline_labels,baseline,projection=None):
    a=graph.adjacency; aa=project(y,r) if projection is None else projection
    bb=project(y,v)
    theta,expected,predicted,intervals=arc(a.indptr,a.indices,a.data,aa,bb)
    candidate=unit(np.cos(theta)*r+np.sin(theta)*v)
    labels=(project(y,candidate)>0).astype(np.uint8)
    value=cut_weight(graph,labels)
    valid=np.array_equal(labels,expected) and abs(value-predicted)<=1e-6 and value>=baseline-1e-8
    return (candidate,labels,value,int(intervals),True) if valid else (r,baseline_labels,baseline,int(intervals),False)
