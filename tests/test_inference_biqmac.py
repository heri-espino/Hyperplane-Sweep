import numpy as np
from hyperplane_sweep.benchmarks.inference import signed_rank,holm,paired_tests
from hyperplane_sweep.benchmarks.biqmac import parse,family
from hyperplane_sweep.eva import benchmark_rank

def test_exact():
    assert signed_rank([1,2,3])['p_raw']==.25
    assert signed_rank([1,1,1])['p_raw']==.25
    assert signed_rank([0,0])['p_raw']==1
    assert signed_rank([1,-1])['p_raw']==1
    np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
    assert len(paired_tests(np.ones((3,48,6)),'test'))==15

def test_native():
    g,m=parse(b'3 3\n1 2 -1.25\n2 3 0\n1 3 2.5\n');assert m==3 and g.m==2 and g.adjacency[0,1]==-1.25
    assert family('pw01_100.0')=='pwd' and benchmark_rank(100,'biqmac')==15
