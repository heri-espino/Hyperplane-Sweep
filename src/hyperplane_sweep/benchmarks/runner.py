"""Development graph runner. Publication execution is blocked by CLI freeze gate."""
from pathlib import Path
import platform,json,hashlib
from dataclasses import asdict,replace
import numpy as np
from threadpoolctl import threadpool_limits
from ..eva import solve_eva,solve_eva_cached,EVAArtifactStore,benchmark_rank
from ..random_streams import rng,FACTOR,INITIAL,PROPOSAL,FALLBACK,ORDER
from ..rounding import run_rounding,METHODS
from ..rounding.geometry import unit,project
from ..benchmarks.identity import source_fingerprint
from ..objective import cut_weight
from .persistence import atomic_json,atomic_npz,sha256

def run_graph(graph,root,dataset_id,graph_id,starts,eva_config,rounding_config,master=2026,resume=False,*,benchmark=None,eva_store=None,factor_master=None):
    if benchmark is not None:
        expected=benchmark_rank(graph.n,benchmark)
        if eva_config.rank is not None and eva_config.rank!=expected:
            raise ValueError('EVA rank conflicts with benchmark protocol')
        eva_config=replace(eva_config,rank=expected)
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    identity={'source_sha256':source_fingerprint(),'graph':graph.digest(),'dataset_id':dataset_id,'benchmark':benchmark,'graph_id':graph_id,'starts':starts,'master':master,'factor_master':master if factor_master is None else factor_master,'eva':asdict(eva_config),'rounding':asdict(rounding_config),'machine':platform.node(),'numpy':np.__version__}
    identity_path=root/'identity.json'
    if identity_path.exists():
        if not resume or json.loads(identity_path.read_text())!=identity:raise ValueError('Run identity mismatch or resume not requested')
    else: atomic_json(identity_path,identity)
    with threadpool_limits(limits=1):
        factor_rng=rng(master if factor_master is None else factor_master,dataset_id,graph_id,stream=FACTOR)
        if eva_store is None:
            y,state=solve_eva(graph,factor_rng,eva_config,root/'eva',resume=resume and (root/'eva/checkpoint.json').exists())
            artifact=None
        else:
            store=eva_store if isinstance(eva_store,EVAArtifactStore) else EVAArtifactStore(eva_store)
            y,state,artifact=solve_eva_cached(graph,factor_rng,eva_config,store,root/'eva',resume=resume and (root/'eva/checkpoint.json').exists())
        summary=dict(state)
        if artifact is not None: summary['artifact']=artifact
        atomic_json(root/'eva_summary.json',summary)
        if state['stop_reason']!='converged':
            atomic_json(root/'coverage.json',{'status':'eva_not_converged','completed':0,'expected':starts*6});return
        if artifact is not None:
            factor_id=artifact['factor_sha256']
        else:
            factor_id=json.loads((root/'eva/checkpoint.json').read_text())['sha256']
        count=0
        for s in range(starts):
            initial=rng(master,dataset_id,graph_id,rounding_start=s,stream=INITIAL).standard_normal(y.shape[1])
            normal_hash=hashlib.sha256(np.asarray(unit(initial),dtype="<f8").tobytes()).hexdigest()
            initial_labels=(project(y,unit(initial))>0).astype(np.uint8)
            partition_hash=hashlib.sha256(np.packbits(initial_labels).tobytes()).hexdigest()
            initial_cut=cut_weight(graph,initial_labels)
            seed_identity={"master":master,"dataset_id":dataset_id,"graph_id":graph_id,"factor_start":0,"rounding_start":s,"initial_stream":INITIAL,"proposal_stream":PROPOSAL,"fallback_stream":FALLBACK,"order_stream":ORDER,"algorithm":"PCG64"}
            paired={"seed_identity":seed_identity,"initial_normal_sha256":normal_hash,"initial_partition_sha256":partition_hash}
            for method in rng(master,dataset_id,graph_id,rounding_start=s,stream=ORDER).permutation(METHODS):
                method=str(method);folder=root/f'start-{s:03d}'/method; path=folder/'trajectory.npz'; receipt=folder/'receipt.json'
                if receipt.exists():
                    rec=json.loads(receipt.read_text());
                    if rec['factor_sha256']!=factor_id or sha256(path)!=rec['trajectory_sha256'] or any(rec.get(k)!=v for k,v in paired.items()) or rec['initial_cut']!=initial_cut:raise ValueError('Resume artifact or shared start mismatch')
                    with np.load(path,allow_pickle=False) as d:
                        x=np.unpackbits(d['best_partition'])[:graph.n]
                        if abs(cut_weight(graph,x)-rec['best_cut'])>1e-8: raise ValueError('Resume cut mismatch')
                else:
                    trace,x,rec=run_rounding(graph,y,method,initial,rng(master,dataset_id,graph_id,rounding_start=s,stream=PROPOSAL),rng(master,dataset_id,graph_id,rounding_start=s,stream=FALLBACK),rounding_config)
                    if rec['initial_cut']!=initial_cut:raise ArithmeticError('Paired initialization mismatch')
                    atomic_npz(path,**trace,best_partition=np.packbits(x));atomic_json(receipt,{**rec,**paired,'factor_sha256':factor_id,'trajectory_sha256':sha256(path),'start':s})
                count+=1
            atomic_json(root/'coverage.json',{'status':'complete' if count==starts*6 else 'partial','completed':count,'expected':starts*6})
