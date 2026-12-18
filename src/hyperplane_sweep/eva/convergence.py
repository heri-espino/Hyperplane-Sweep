import numpy as np
from numba import njit

@njit(cache=True,nogil=True)
def audit_factor(ptr,idx,w,y):
    unit=0.; stationarity=0.
    for i in range(len(y)):
        norm=0.; dot=0.; h=np.zeros(y.shape[1],np.float64)
        for k in range(ptr[i],ptr[i+1]):
            j=idx[k]
            for d in range(y.shape[1]): h[d]+=w[k]*np.float64(y[j,d])
        for d in range(y.shape[1]):
            v=np.float64(y[i,d]); norm+=v*v; dot-=v*h[d]
        if not np.isfinite(norm): return np.inf,np.inf
        norm=np.sqrt(norm); unit=max(unit,abs(norm-1.))
        hn=np.sqrt(np.dot(h,h))
        if hn>1e-15 and norm>0:
            stationarity=max(stationarity,np.arccos(min(1.,max(-1.,dot/(hn*norm)))))
    return unit,stationarity
