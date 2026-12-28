"""Parallel local-field coordinate update over independent color rows."""
import numpy as np
from numba import njit,prange

@njit(cache=True,parallel=True,nogil=True)
def update_rows(ptr,idx,w,y,rows):
    cos=np.ones(len(rows),np.float64)
    for k in prange(len(rows)):
        i=rows[k]; h=np.zeros(y.shape[1],np.float64)
        for e in range(ptr[i],ptr[i+1]):
            j=idx[e]
            for d in range(y.shape[1]): h[d]+=w[e]*np.float64(y[j,d])
        norm=np.sqrt(np.dot(h,h))
        if norm<=1e-15: continue # zero field: retain current row
        oldnorm=0.; dot=0.
        for d in range(y.shape[1]):
            old=np.float64(y[i,d]); oldnorm+=old*old; dot-=old*h[d]
        cos[k]=min(1.,max(-1.,dot/(norm*np.sqrt(oldnorm))))
        for d in range(y.shape[1]): y[i,d]=-h[d]/norm
    return float(np.min(cos)) if len(rows) else 1.
