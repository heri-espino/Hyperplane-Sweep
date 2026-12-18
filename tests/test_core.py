import numpy as np
import pytest
from numba import set_num_threads,get_num_threads
from hyperplane_sweep import Graph,EVAConfig,solve_eva,RoundingConfig,run_rounding
from hyperplane_sweep.objective import cut_weight,factor_objective
from hyperplane_sweep.eva import prescribed_rank,benchmark_rank
from hyperplane_sweep.eva.coloring import color_groups
from hyperplane_sweep.rounding.geometry import unit,tangent,project
from hyperplane_sweep.rounding.hyperplane_sweep.arc_search import sweep
from hyperplane_sweep.rounding.hyperplane_sweep.parallel_directions import batch
from hyperplane_sweep.rounding import METHODS
from hyperplane_sweep.benchmarks.analysis import paired_summary

@pytest.fixture(autouse=True)
def threads(): set_num_threads(min(2,get_num_threads()))

def signed():
    return Graph.from_edges(5,[0,0,1,2,3],[1,3,2,3,4],[2,-3,4,2,-1])

def test_rank_and_coloring():
    assert prescribed_rank(7733822)==3933 and prescribed_rank(800)==41
    g=signed()
    for rows in color_groups(g):assert g.adjacency[rows][:,rows].nnz==0

def test_score():
    assert cut_weight(signed(),[0,1,0,1,0])==4
    with pytest.raises(ValueError):cut_weight(signed(),[0,1,2,0,0])

def test_arc_against_exhaustive_intervals():
    g=signed(); rng=np.random.default_rng(2)
    for _ in range(25):
        y=rng.normal(size=(5,3));y/=np.linalg.norm(y,axis=1)[:,None];r=unit(rng.normal(size=3));v=tangent(r,rng.normal(size=3));x=(y@r>0).astype(np.uint8)
        a,b=y@r,y@v;roots=np.unique(np.arctan(-a[b!=0]/b[b!=0]));bounds=np.r_[-np.pi/2,roots,np.pi/2];angles=(bounds[:-1]+bounds[1:])/2
        exact=max([cut_weight(g,(y@(np.cos(t)*r+np.sin(t)*v)>0)) for t in angles]+[cut_weight(g,x)])
        _,xx,value,_,ok=sweep(g,y,r,v,x,cut_weight(g,x));assert ok and value==exact==cut_weight(g,xx)

def test_parallel_determinism():
    g=signed();rng=np.random.default_rng(5);y=rng.normal(size=(5,3));y/=np.linalg.norm(y,axis=1)[:,None];r=unit(rng.normal(size=3));x=(y@r>0).astype(np.uint8);z=rng.normal(size=(8,3));c=cut_weight(g,x)
    a=batch(g,y,r,x,c,z,1);b=batch(g,y,r,x,c,z,2)
    np.testing.assert_array_equal(a[1],b[1]);assert a[2:]==b[2:]

def test_eva_and_resume(tmp_path):
    g=signed();cfg=EVAConfig(min_sweeps=4,max_sweeps=20,objective_window=3,storage='memmap')
    y,s=solve_eva(g,np.random.default_rng(1),cfg,tmp_path);assert np.allclose(np.linalg.norm(y,axis=1),1,atol=1e-6);assert s['objective']==factor_objective(g,y);assert np.min(np.diff(s['history']))>=-1e-6
    z,t=solve_eva(g,np.random.default_rng(1),cfg,tmp_path,resume=True);np.testing.assert_array_equal(y,z);assert s==t

def test_all_methods():
    g=signed();rng=np.random.default_rng(1);y=rng.normal(size=(5,3));y/=np.linalg.norm(y,axis=1)[:,None];initial=rng.normal(size=3)
    for method in METHODS:
        t,x,r=run_rounding(g,y,method,initial,np.random.default_rng(2),np.random.default_rng(3),RoundingConfig(regime='directions',direction_budget=5,max_rounds=12,workers=2))
        assert (np.diff(t['best'])>=0).all() and cut_weight(g,x)==r['best_cut']
        if method!='kmeans_nm':assert r['directions']==5
        else:assert r['directions']==0

def test_statistics():
    v=np.arange(3*4*6).reshape(3,4,6);s=paired_summary(v,draws=20);assert len(s['pairs'])==15 and s['pairs'][0]['second_minus_first']==1

def test_benchmark_rank_policy():
    assert benchmark_rank(7733822,'snap_dimacs10')==100
    assert benchmark_rank(800,'gset')==41
    with pytest.raises(ValueError): benchmark_rank(99,'snap_dimacs10')
    with pytest.raises(ValueError): benchmark_rank(800,'unknown')
    g=signed(); cfg=EVAConfig(rank=2,min_sweeps=3,max_sweeps=4,objective_window=2)
    y,state=solve_eva(g,np.random.default_rng(1),cfg)
    assert y.shape==(5,2) and state['identity']['rank']==2
    with pytest.raises(ValueError): solve_eva(g,np.random.default_rng(1),EVAConfig(rank=6))
    with pytest.raises(ValueError): solve_eva(g,np.random.default_rng(1),EVAConfig(rank=2.5))


def test_paired_48_seed_policy():
    from hyperplane_sweep.random_streams import rng,INITIAL,PROPOSAL,FALLBACK
    import hashlib
    for dataset,graph,rank in [(1,1,41),(2,6,100)]:
        hashes=set()
        for s in range(48):
            normals=[rng(2026,dataset,graph,rounding_start=s,stream=INITIAL).standard_normal(rank) for _ in METHODS]
            for normal in normals[1:]:np.testing.assert_array_equal(normal,normals[0])
            hashes.add(hashlib.sha256(normals[0].tobytes()).hexdigest())
            a=rng(2026,dataset,graph,rounding_start=s,stream=PROPOSAL).standard_normal((32,rank))
            b=rng(2026,dataset,graph,rounding_start=s,stream=PROPOSAL).standard_normal((96,rank))
            np.testing.assert_array_equal(a,b[:32])
            assert not np.array_equal(a[0],rng(2026,dataset,graph,rounding_start=s,stream=FALLBACK).standard_normal(rank))
        assert len(hashes)==48
