"""Paired graph-equal analysis, conditional on complete matched cohorts."""
import numpy as np
from itertools import combinations
from ..rounding import METHODS

def paired_summary(values,draws=10000,seed=3801):
    """values: complete graph x paired start x six method array (one dataset)."""
    v=np.asarray(values,float)
    if v.ndim!=3 or v.shape[2]!=6 or not np.isfinite(v).all() or min(v.shape[:2])<1:raise ValueError('Complete matched cohort required')
    m=v.mean(axis=1); rng=np.random.default_rng(seed)
    sample=rng.integers(0,len(m),size=(draws,len(m)))
    out={'methods':{},'pairs':[]}
    for j,h in enumerate(METHODS):
        z=m[:,j];out['methods'][h]={'mean':float(z.mean()),'median_of_medians':float(np.median(np.median(v[:,:,j],axis=1))),'best_of_starts_mean':float(v[:,:,j].max(axis=1).mean()),'ci95':np.quantile(z[sample].mean(axis=1),[.025,.975]).tolist()}
    for a,b in combinations(range(6),2):
        d=m[:,b]-m[:,a];out['pairs'].append({'first':METHODS[a],'second':METHODS[b],'second_minus_first':float(d.mean()),'ci95':np.quantile(d[sample].mean(axis=1),[.025,.975]).tolist(),'wins':int((d>1e-8).sum()),'ties':int((abs(d)<=1e-8).sum()),'losses':int((d< -1e-8).sum())})
    return out
