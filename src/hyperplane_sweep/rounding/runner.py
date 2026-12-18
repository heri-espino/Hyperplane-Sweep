"""Six rounding methods; shared starts, independent proposal and fallback RNGs."""
import time
import numpy as np
from .geometry import unit,project,tangent
from .goemans_williamson import propose
from .spherical_kmeans import lloyd_step
from .hyperplane_sweep.arc_search import sweep
from .hyperplane_sweep.centroid_directions import centroid_tangent
from .hyperplane_sweep.parallel_directions import batch
from .stopping import RoundingConfig
from ..objective import cut_weight
METHODS=('gw','kmeans_nm','hs','chs','phs32','phs96')
WIDTH={'phs32':32,'phs96':96}

def run_rounding(graph,y,method,initial,proposal_rng,fallback_rng,config=RoundingConfig()):
    c=config
    if method not in METHODS or c.regime not in ('patience','directions','time') or min(c.workers,c.patience,c.max_rounds,c.direction_budget,c.wall_seconds)<=0: raise ValueError('Invalid rounding profile')
    if y.ndim!=2 or y.shape[0]!=graph.n or y.shape[1]<2: raise ValueError('Incompatible factor; rank >=2 required')
    r=unit(initial); x=(project(y,r)>0).astype(np.uint8); current=x.copy();best=cut_weight(graph,x); initial_cut=best
    # Warm relevant JIT code without consuming experiment streams.
    if method in ('hs','chs','phs32','phs96'):
        z=np.zeros_like(r);z[np.argmin(np.abs(r))]=1.;sweep(graph,y,r,tangent(r,z),x,best)
    traces={'round':[0],'directions':[0],'assignments':[0],'intervals':[0],'cut':[best],'best':[best],'wall_ns':[0],'cpu_ns':[0],'invalid':[0]}
    w0=time.perf_counter_ns();p0=time.process_time_ns(); directions=assignments=intervals=invalid=rounds=0; last=0; improved=False; reason=''
    while True:
        if c.regime=='time' and (time.perf_counter_ns()-w0)/1e9>=c.wall_seconds: reason='wall_limit';break
        if c.regime=='directions' and method!='kmeans_nm' and directions>=c.direction_budget: reason='direction_budget';break
        if (c.regime=='patience' or method=='kmeans_nm') and rounds>=c.max_rounds: reason='round_limit';break
        if c.regime=='patience' and rounds-last>=c.patience: reason='patience';break
        rounds+=1; stable=False; rr=r; xx=x
        if method=='kmeans_nm':
            xx,value,stable=lloyd_step(graph,y,current,fallback_rng); current=xx;assignments+=1;intervals+=1
        elif method=='gw':
            rr,xx,value=propose(graph,y,proposal_rng.standard_normal(y.shape[1]));directions+=1;intervals+=1
        elif method in WIDTH:
            width=WIDTH[method] if c.regime!='directions' else min(WIDTH[method],c.direction_budget-directions)
            z=proposal_rng.standard_normal((width,y.shape[1]))
            rr,xx,value,iv,inv,_=batch(graph,y,r,x,best,z,min(c.workers,width));directions+=width;intervals+=iv;invalid+=inv
        else:
            z=proposal_rng.standard_normal(y.shape[1]); v=centroid_tangent(y,x,r,z,improved) if method=='chs' else tangent(r,z)
            rr,xx,value,iv,ok=sweep(graph,y,r,v,x,best);directions+=1;intervals+=iv;invalid+=int(not ok)
        improved=value>best+1e-8
        if improved: best=value;x=xx.copy();r=rr.copy();last=rounds
        for k,v in [('round',rounds),('directions',directions),('assignments',assignments),('intervals',intervals),('cut',value),('best',best),('wall_ns',time.perf_counter_ns()-w0),('cpu_ns',time.process_time_ns()-p0),('invalid',invalid)]:traces[k].append(v)
        if stable: reason='stable_labels';break
    if cut_weight(graph,x)!=best: raise ArithmeticError('Final cut audit failed')
    return {k:np.asarray(v) for k,v in traces.items()},x,{'method':method,'initial_cut':initial_cut,'best_cut':best,'stop_reason':reason,'rounds':rounds,'directions':directions,'assignments':assignments,'invalid_candidates':invalid}
