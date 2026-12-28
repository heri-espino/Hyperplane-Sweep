"""Publication display policy; never change measured coordinates."""
from pathlib import Path
import numpy as np
from ..rounding import METHODS
from .inference import holm
NAMES=['GW','KMeansNM','HS','CHS','PHS32','PHS96']
WINDOWS={}

def median_plot(x,y,cohort,output,colors=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator,LogLocator,LogFormatterMathtext
    x=np.asarray(x,float); y=np.asarray(y,float)
    if x.ndim!=1 or y.shape!=(6,len(x)) or not np.isfinite(x).all() or not np.isfinite(y).all() or x[0]!=0 or np.any(np.diff(x)<=0): raise ValueError('Invalid measured curves')
    fig,ax=plt.subplots(figsize=(4.35,2.9)); fig.subplots_adjust(left=.20,right=.965,bottom=.23,top=.82)
    keep=x>0
    for i,name in enumerate(NAMES): ax.step(x[keep],y[i,keep],where='post',label=name,**({'color':colors[name]} if colors else {}))
    ax.set(xscale='log',xlabel='Elapsed wall-clock time (seconds)',ylabel='Median reference quality (%)')
    if cohort in WINDOWS:
        xl,yl=WINDOWS[cohort]
        if x[keep][0]>xl[0] or x[-1]<xl[1]: raise ValueError('Display window exceeds measured positive domain; choose a documented new window')
        ax.set(xlim=xl,ylim=yl)
    ax.xaxis.set_major_locator(LogLocator(base=10)); ax.xaxis.set_major_formatter(LogFormatterMathtext()); ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    for side in ('top','right'): ax.spines[side].set_visible(False)
    for side in ('left','bottom'): ax.spines[side].set_position(('outward',5))
    fig.legend(*ax.get_legend_handles_labels(),ncol=6,loc='upper center',fontsize=7.5,frameon=False)
    save(fig,output)


def median_iteration_plot(iterations, y, output, colors=None):
    """Plot median incumbent quality against each method's native iterations."""
    import matplotlib.pyplot as plt
    x = np.asarray(iterations, float)
    values = np.asarray(y, float)
    if (x.ndim != 1 or values.shape != (6, len(x)) or len(x) == 0
            or not np.isfinite(x).all() or not np.isfinite(values).all()
            or x[0] != 0 or np.any(np.diff(x) <= 0)):
        raise ValueError("Invalid native-iteration convergence curves")
    fig, ax = plt.subplots(figsize=(4.35, 2.9))
    fig.subplots_adjust(left=.20, right=.965, bottom=.23, top=.82)
    for i, name in enumerate(NAMES):
        ax.step(x, values[i], where="post", label=name,
                **({"color": colors[name]} if colors else {}))
    ax.set(xlabel="Native algorithm iteration", ylabel="Median reference quality (%)")
    ax.grid(axis="y", alpha=.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), ncol=6, loc="upper center",
               fontsize=7.5, frameon=False)
    save(fig, output)


def median_cpu_plot(cpu_seconds, y, output, colors=None):
    """Plot incumbent quality against cumulative process CPU-seconds."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, LogLocator, LogFormatterMathtext
    x = np.asarray(cpu_seconds, float)
    values = np.asarray(y, float)
    if (x.ndim != 1 or values.shape != (6, len(x)) or len(x) == 0
            or not np.isfinite(x).all() or not np.isfinite(values).all()
            or x[0] != 0 or np.any(np.diff(x) <= 0)):
        raise ValueError("Invalid CPU-time convergence curves")
    keep = x > 0
    if not np.any(keep):
        raise ValueError("CPU-time curves require at least one positive CPU-time observation")
    fig, ax = plt.subplots(figsize=(4.35, 2.9))
    fig.subplots_adjust(left=.20, right=.965, bottom=.23, top=.82)
    for i, name in enumerate(NAMES):
        ax.step(x[keep], values[i, keep], where="post", label=name,
                **({"color": colors[name]} if colors else {}))
    ax.set(xscale="log", xlabel="Cumulative process CPU time (CPU-seconds)",
           ylabel="Median reference quality (%)")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), ncol=6, loc="upper center",
               fontsize=7.5, frameon=False)
    save(fig, output)

def save(fig,output):
    import matplotlib.pyplot as plt
    p=Path(output); p.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png'): fig.savefig(p.with_suffix('.'+ext),dpi=300)
    plt.close(fig)

def holm_plot(rows,output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Patch
    from itertools import combinations
    cohorts=list(dict.fromkeys(r['cohort'] for r in rows)); fig,axes=plt.subplots(1,len(cohorts),squeeze=False,figsize=(3.7*len(cohorts),3.85))
    colors=['#c5dfeb','#f4cda9','#e9e9e9']
    for ax,c in zip(axes[0],cohorts):
        rr=[r for r in rows if r['cohort']==c]
        if len(rr)!=15 or {(r['A'],r['B']) for r in rr}!=set(combinations(METHODS,2)) or not np.allclose(holm([r['p_raw'] for r in rr]),[r['p_holm'] for r in rr],rtol=1e-12,atol=0): raise ValueError('Invalid Holm family')
        for r in rr:
            i,j=METHODS.index(r['A']),METHODS.index(r['B'])-1; p=r['p_holm']; e=r['rank_biserial']; k=(0 if e>0 else 1) if p<=.05 else 2
            ax.add_patch(Rectangle((j-.47,i-.47),.94,.94,color=colors[k])); ax.text(j,i,f'{p:.2g}',ha='center',va='center',fontsize=8)
        ax.set(xlim=(-.5,4.5),ylim=(4.5,-.5),aspect='equal',title=f'{c} (n={rr[0]["n"]})'); ax.set_xticks(range(5),NAMES[1:],rotation=38,ha='left'); ax.set_yticks(range(5),NAMES[:-1]); ax.xaxis.tick_top(); ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.subplots_adjust(top=.72,bottom=.18,wspace=.45); fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Column favored','Row favored','Not significant'])],loc='lower center',ncol=3,frameon=False); save(fig,output)
