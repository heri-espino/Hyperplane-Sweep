import numpy as np

def unit(x):
    x=np.asarray(x,dtype=np.float64); n=np.linalg.norm(x)
    if not np.isfinite(n) or n<=1e-13: raise ValueError('Degenerate direction')
    return x/n

def tangent(r,z):
    v=z-(z@r)*r
    if np.linalg.norm(v)<=1e-13:
        v=np.zeros_like(r);v[np.argmin(np.abs(r))]=1.;v-=v@r*r
    return unit(v)

def project(y,r,block=4096):
    """Never cast the complete factor to float64; stage a bounded row block."""
    out=np.empty(len(y),np.float64)
    for i in range(0,len(y),block): out[i:i+block]=np.asarray(y[i:i+block],dtype=np.float64)@r
    return out

def cluster_sums(y,x,block=4096):
    sums=np.zeros((2,y.shape[1]),np.float64)
    for i in range(0,len(y),block):
        z=np.asarray(y[i:i+block],dtype=np.float64); q=x[i:i+block]
        for k in (0,1): sums[k]+=z[q==k].sum(axis=0)
    return sums
