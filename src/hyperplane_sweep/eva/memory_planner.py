"""Conservative lower bounds; not a guarantee of available workspace."""
import math, shutil
from pathlib import Path
import numpy as np
import psutil

def prescribed_rank(n):
    if n<1: raise ValueError('n must be positive')
    return min(n, math.isqrt(2*(n+1)-1)+1)

def benchmark_rank(n, benchmark):
    """Publication draft rank policy; never silently lower a requested rank."""
    if benchmark in ('gset','biqmac'):
        return prescribed_rank(n)
    if benchmark == 'snap_dimacs10':
        if n < 100:
            raise ValueError('SNAP/DIMACS10 requires rank 100 and n >= 100')
        return 100
    raise ValueError(f'Unknown benchmark: {benchmark}')


def memory_plan(n,rank,dtype, directory):
    size=n*rank*np.dtype(dtype).itemsize
    return {'factor_bytes':size,'host_available_bytes':psutil.virtual_memory().available,
            'disk_free_bytes':shutil.disk_usage(Path(directory)).free,
            'checkpoint_minimum_bytes':2*size,'working_and_checkpoint_peak_lower_bound':4*size,'note':'Excludes graph, workspaces, page cache and GPU allocations'}
