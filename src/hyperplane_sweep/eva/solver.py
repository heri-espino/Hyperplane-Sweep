"""Candidate unified EVA, not yet a frozen publication solver."""
from dataclasses import dataclass,asdict
from pathlib import Path
from numbers import Integral
import time, platform
import numpy as np
import scipy, numba
from .coloring import color_groups
from .cpu_backend import update_rows
from .memory_planner import prescribed_rank,memory_plan
from .convergence import audit_factor
from .checkpoint import save_checkpoint,load_checkpoint
from ..benchmarks.identity import source_fingerprint
from .fingerprint import eva_solver_fingerprint
from ..objective import factor_objective

@dataclass(frozen=True)
class EVAConfig:
    backend:str='cpu'
    storage:str='resident'
    dtype:str='float32'
    min_sweeps:int=50
    max_sweeps:int=10000
    objective_window:int=20
    relative_tolerance:float=1e-5
    angular_tolerance:float=1e-3
    unit_tolerance:float=1e-6
    stationarity_tolerance:float=1e-3
    checkpoint_seconds:float=300.
    gpu_fraction:float=.5
    neighbor_block:int=1024
    rank:int|None=None

def solve_eva(graph,rng,config=EVAConfig(),folder=None,resume=False):
    c=config; n=graph.n; a=graph.adjacency
    r=prescribed_rank(n) if c.rank is None else c.rank
    if isinstance(r,bool) or not isinstance(r,Integral) or not 1<=r<=n:
        raise ValueError('Explicit EVA rank must be an integer in [1,n]')
    r=int(r)
    if c.backend not in ('cpu','cuda','hybrid') or c.storage not in ('resident','memmap') or c.dtype not in ('float32','float64'): raise ValueError('Unsupported profile')
    if min(c.min_sweeps,c.max_sweeps,c.objective_window,c.checkpoint_seconds,c.relative_tolerance,c.angular_tolerance,c.unit_tolerance,c.stationarity_tolerance,c.neighbor_block)<=0 or c.min_sweeps>c.max_sweeps: raise ValueError('Invalid EVA settings')
    root=Path(folder) if folder else None
    if root: root.mkdir(parents=True,exist_ok=True)
    if (c.storage=='memmap' or resume) and root is None: raise ValueError('Folder required')
    if root and (root/'checkpoint.json').exists() and not resume: raise FileExistsError('Existing checkpoint: explicit resume required')
    identity={'source_sha256':source_fingerprint(),'eva_source_sha256':eva_solver_fingerprint(),'graph_sha256':graph.digest(),'rank':r,'config':asdict(c),'initial_rng':rng.bit_generator.state,'numpy':np.__version__,'scipy':scipy.__version__,'numba':numba.__version__,'threads':numba.get_num_threads(),'machine':platform.node()}
    backend=None
    if c.backend=='cuda':
        from .cuda_backend import CUDABackend
        backend=CUDABackend(c.neighbor_block)
    elif c.backend=='hybrid':
        from .hybrid_backend import HybridBackend
        backend=HybridBackend(c.gpu_fraction,c.neighbor_block)
    if root:
        plan=memory_plan(n,r,c.dtype,root)
        if plan['disk_free_bytes']<4*plan['factor_bytes']: raise MemoryError('Insufficient space for working factor, two checkpoint slots and temporary replacement')
        if c.storage=='resident' and plan['host_available_bytes']<2*plan['factor_bytes']: raise MemoryError('Insufficient host memory margin; choose predefined memmap profile')
    if c.storage=='memmap': y=np.lib.format.open_memmap(root/'working.npy',mode='w+',dtype=c.dtype,shape=(n,r))
    else: y=np.empty((n,r),dtype=c.dtype)
    if resume:
        old,state=load_checkpoint(root,identity)
        for i in range(0,n,4096): y[i:i+4096]=old[i:i+4096]
        history=state['history']; start=state['sweep']; prior=state['elapsed_seconds']
        if state['stop_reason'] in ('converged','sweep_limit'): return y,state
    else:
        for i in range(0,n,4096):
            z=rng.standard_normal((min(4096,n-i),r)); z/=np.linalg.norm(z,axis=1)[:,None];y[i:i+len(z)]=z
        history=[factor_objective(graph,y)]; start=0; prior=0.
    colors=color_groups(graph); started=time.monotonic(); last=started
    for t in range(start+1,c.max_sweeps+1):
        lowest=1.
        for rows in colors:
            v=update_rows(a.indptr,a.indices,a.data,y,rows) if backend is None else backend.update(a,y,rows)
            lowest=min(lowest,v)
        f=factor_objective(graph,y)
        if not np.isfinite(f) or f<history[-1]-1e-7*max(1.,abs(history[-1])): raise ArithmeticError('Objective decreased or nonfinite')
        history.append(f); angle=float(np.arccos(np.clip(lowest,-1,1)))
        delta=(f-history[-1-c.objective_window])/max(1.,abs(history[-1-c.objective_window])) if t>=c.objective_window else None
        reason='running'; unit=stat=None
        if t>=c.min_sweeps and delta is not None and -1e-7<=delta<=c.relative_tolerance and angle<=c.angular_tolerance:
            unit,stat=map(float,audit_factor(a.indptr,a.indices,a.data,y))
            if unit<=c.unit_tolerance and stat<=c.stationarity_tolerance: reason='converged'
        if t==c.max_sweeps and reason!='converged': reason='sweep_limit'
        if reason!='running' and unit is None: unit,stat=map(float,audit_factor(a.indptr,a.indices,a.data,y))
        state={'identity':identity,'sweep':t,'objective':f,'history':history,'angle':angle,'relative_window':delta,'unit_error':unit,'stationarity_angle':stat,'stop_reason':reason,'elapsed_seconds':prior+time.monotonic()-started}
        if root and (time.monotonic()-last>=c.checkpoint_seconds or reason!='running'):
            save_checkpoint(root,y,state);last=time.monotonic()
        if reason!='running': break
    return y,state
