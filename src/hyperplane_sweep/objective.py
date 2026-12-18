"""Independent signed cut scoring and bounded-memory factor objective."""
import numpy as np
from numba import njit

@njit(cache=True,nogil=True)
def score_csr(ptr, idx, weights, x):
    total=0.
    for i in range(len(x)):
        for k in range(ptr[i],ptr[i+1]):
            j=idx[k]
            if j>i and x[i]!=x[j]: total+=weights[k]
    return total

def cut_weight(graph, labels):
    x=np.asarray(labels)
    if x.shape!=(graph.n,) or not np.all((x==0)|(x==1)):
        raise ValueError('Expected binary labels')
    a=graph.adjacency
    return float(score_csr(a.indptr,a.indices,a.data,x))

@njit(cache=True,nogil=True)
def _factor_objective(ptr,idx,w,y):
    value=0.
    for i in range(len(y)):
        for k in range(ptr[i],ptr[i+1]):
            j=idx[k]
            if j>i:
                dot=0.
                for d in range(y.shape[1]): dot+=np.float64(y[i,d])*np.float64(y[j,d])
                value+=0.5*w[k]*(1.-dot)
    return value

def factor_objective(graph,y):
    a=graph.adjacency
    return float(_factor_objective(a.indptr,a.indices,a.data,y))
