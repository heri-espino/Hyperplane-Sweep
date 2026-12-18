"""Experimental bounded GPU staging. Correctness pilot required; not optimized.
Host factor stays resident or file-backed. Transfer one neighbor block at a time.
"""
import numpy as np

class CUDABackend:
    def __init__(self, neighbor_block=1024):
        try: import cupy as cp
        except ImportError as e: raise RuntimeError('Install CUDA extra and validate device') from e
        if cp.cuda.runtime.getDeviceCount()<1: raise RuntimeError('No CUDA device')
        self.cp=cp; self.block=neighbor_block
    def update(self, a,y,rows):
        cp=self.cp; lowest=1.
        for i in rows:
            h=cp.zeros(y.shape[1],dtype=cp.float64)
            lo,hi=a.indptr[i:i+2]
            for p in range(lo,hi,self.block):
                end=min(hi,p+self.block)
                v=cp.asarray(y[a.indices[p:end]],dtype=cp.float64)
                w=cp.asarray(a.data[p:end],dtype=cp.float64)
                h+=w@v
            norm=float(cp.linalg.norm(h).get())
            if norm<=1e-15: continue
            new=cp.asnumpy(-h/norm); old=np.asarray(y[i],dtype=np.float64)
            lowest=min(lowest,float(np.clip(old@new/np.linalg.norm(old),-1,1)))
            y[i]=new
        return lowest
