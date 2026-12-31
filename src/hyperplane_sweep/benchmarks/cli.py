from pathlib import Path
import argparse,json,sys,os
import yaml
import numpy as np
from numba import set_num_threads,get_num_threads
from ..graph import Graph
from ..eva import EVAConfig,benchmark_rank
from ..rounding import RoundingConfig
from .runner import run_graph

ROOT=Path(__file__).resolve().parents[3]
def main(argv=None):
    p=argparse.ArgumentParser(description='Development reproduction entry point; paper campaign not frozen')
    p.add_argument('--profile',choices=['validate','smoke','gset','snap','biqmac','paper','figures'],default='validate')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--master',type=int,default=2026,help='Master seed for rounding starts')
    p.add_argument('--factor-master',type=int,default=None,help='Fixed master seed for EVA initialization; defaults to --master')
    p.add_argument('--output',type=Path,default=Path('results/validation/smoke'));p.add_argument('--threads',type=int,default=2)
    store_env=os.environ.get('HYPERPLANE_SWEEP_EVA_STORE')
    p.add_argument('--eva-store',type=Path,default=Path(store_env) if store_env else None,help='Optional persistent directory for verified reusable EVA factors')
    p.add_argument('--backend',choices=['cpu','cuda','hybrid'],default='cpu');p.add_argument('--storage',choices=['resident','memmap'],default='resident')
    a=p.parse_args(argv)
    if a.dry_run:
        protocol=yaml.safe_load((ROOT/'configs/paper-v1.draft.yaml').read_text())
        methods=len(protocol['rounding']['methods'])
        cfg={}
        for name,b in protocol['benchmarks'].items():
            cfg[name]={'graphs':b['graph_count'],'starts':b['rounding_starts'],'trajectories':b['graph_count']*b['rounding_starts']*methods,'eva_factors':b['graph_count']*b['eva_starts']}
            cfg[name].update({k:b[k] for k in ('rank','rank_rule') if k in b})
        print(json.dumps({'status':'draft_not_frozen','profile':a.profile,'master_seed':protocol['rng']['master_seed'],'campaign':cfg,'total_trajectories':sum(b['trajectories'] for b in cfg.values()),'great_britain_rank':benchmark_rank(7733822,'snap_dimacs10'),'paper_execution_enabled':False},indent=2));return 0
    if a.profile not in ('smoke','validate'):
        p.error('Publication profiles intentionally disabled: complete freeze gates in docs/RELEASE_GATES.md')
    set_num_threads(min(a.threads,get_num_threads()))
    # deterministic signed bipartite graph with stable easy optimum
    g=Graph.from_edges(6,np.array([0,0,1,1,2,2]),np.array([3,4,4,5,3,5]),np.ones(6))
    run_graph(g,a.output,0,0,2,EVAConfig(backend=a.backend,storage=a.storage,min_sweeps=5,objective_window=3,max_sweeps=100),RoundingConfig(patience=3,max_rounds=8,workers=a.threads),master=a.master,resume=a.resume,eva_store=a.eva_store,factor_master=a.factor_master)
    print((a.output/'coverage.json').read_text());return 0
