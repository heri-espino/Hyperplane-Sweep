"""Schedule-independent RNG streams; do not use Python hash()."""
import numpy as np
FACTOR=0; INITIAL=1; PROPOSAL=2; FALLBACK=3; ORDER=4

def rng(master, dataset, graph, factor_start=0, rounding_start=0, stream=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([master,dataset,graph,factor_start,rounding_start,stream])))
