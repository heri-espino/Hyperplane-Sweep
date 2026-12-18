import numpy as np
from hyperplane_sweep import Graph,solve_eva,EVAConfig,run_rounding,RoundingConfig
from hyperplane_sweep.random_streams import rng
G=Graph.from_edges(4,[0,1,2,3],[1,2,3,0],[1,1,1,1])
y,state=solve_eva(G,rng(2026,0,0),EVAConfig(min_sweeps=5,objective_window=3,max_sweeps=100))
trace,labels,receipt=run_rounding(G,y,'hs',rng(2026,0,0,stream=1).normal(size=y.shape[1]),rng(2026,0,0,stream=2),rng(2026,0,0,stream=3),RoundingConfig(patience=3,max_rounds=10))
print(state['stop_reason'],receipt,labels)
