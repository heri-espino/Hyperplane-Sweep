"""E059-compatible exact conditional signed-rank tests; graph is the unit."""
from itertools import combinations
import numpy as np
from scipy.stats import rankdata
from ..rounding import METHODS

def signed_rank(delta):
    d=np.round(np.asarray(delta,float),10)
    if d.ndim!=1 or not len(d) or not np.isfinite(d).all(): raise ValueError('Finite graph differences required')
    w,t,l=int(sum(d>0)),int(sum(d==0)),int(sum(d<0)); z=d[d!=0]
    ranks=np.rint(2*rankdata(abs(z),method='average')).astype(int)
    total=int(ranks.sum()); pos=int(ranks[z>0].sum())
    counts=[0]*(total+1); counts[0]=1; reach=0
    for r in map(int,ranks):
        for k in range(reach,-1,-1): counts[k+r]+=counts[k]
        reach+=r
    p=sum(v for k,v in enumerate(counts) if abs(2*k-total)>=abs(2*pos-total))/2**len(z)
    return dict(n=len(d),nonzero=len(z),Wplus=pos/2,Wminus=(total-pos)/2,p_raw=p,rank_biserial=(2*pos-total)/total if total else 0.,mean_difference_pp=float(np.mean(delta)),median_difference_pp=float(np.median(delta)),wins=w,ties=t,losses=l)

def holm(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('Invalid p values')
    order=np.argsort(p,kind='stable'); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out

def paired_tests(values, cohort, alpha=.05):
    """Complete graph x start x method array of reference percentages, one cohort."""
    v=np.asarray(values,float)
    if v.ndim!=3 or v.shape[2]!=6 or min(v.shape[:2])<1 or not np.isfinite(v).all(): raise ValueError('Complete matched cohort required')
    m=v.mean(axis=1); rows=[]
    for i,j in combinations(range(6),2): rows.append(dict(cohort=cohort,A=METHODS[i],B=METHODS[j],**signed_rank(m[:,j]-m[:,i])))
    for row,p in zip(rows,holm([r['p_raw'] for r in rows])): row.update(p_holm=float(p),reject_0_05=bool(p<=alpha))
    return rows
