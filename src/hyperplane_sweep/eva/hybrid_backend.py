"""Prototype CPU/GPU color partition. Disjoint rows; sequential device dispatch.
Not the old optimized E050 GPU kernel; concurrency and performance are unvalidated.
"""
from .cpu_backend import update_rows
from .cuda_backend import CUDABackend
class HybridBackend:
    def __init__(self, gpu_fraction=0.5, neighbor_block=1024):
        if not 0<gpu_fraction<1: raise ValueError('gpu_fraction must be in (0,1)')
        self.fraction=gpu_fraction; self.gpu=CUDABackend(neighbor_block)
    def update(self,a,y,rows):
        split=int(len(rows)*(1-self.fraction))
        return min(update_rows(a.indptr,a.indices,a.data,y,rows[:split]),self.gpu.update(a,y,rows[split:]))
