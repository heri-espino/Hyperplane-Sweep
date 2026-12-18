"""Canonical undirected graph: symmetric CSR, zero diagonal, signed weights."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
from scipy import sparse, io

@dataclass(frozen=True)
class Graph:
    adjacency: sparse.csr_matrix

    def __post_init__(self):
        a = sparse.csr_matrix(self.adjacency, dtype=np.float64, copy=True)
        if a.shape[0] != a.shape[1] or a.shape[0] == 0:
            raise ValueError('Expected nonempty square adjacency')
        a.sum_duplicates(); a.eliminate_zeros(); a.sort_indices()
        if not np.isfinite(a.data).all() or np.any(a.diagonal() != 0):
            raise ValueError('Nonfinite weights or self loops')
        if (a != a.T).nnz:
            raise ValueError('Asymmetric adjacency; preprocessing must be explicit')
        object.__setattr__(self, 'adjacency', a)

    @property
    def n(self): return self.adjacency.shape[0]
    @property
    def m(self): return self.adjacency.nnz // 2
    def digest(self):
        h = hashlib.sha256()
        for arr, dtype in [(np.array([self.n]), '<i8'), (self.adjacency.indptr, '<i8'), (self.adjacency.indices, '<i8'), (self.adjacency.data, '<f8')]:
            h.update(np.asarray(arr, dtype=dtype).tobytes())
        return h.hexdigest()

    @classmethod
    def from_edges(cls, n, i, j, w):
        i,j,w = np.asarray(i),np.asarray(j),np.asarray(w,dtype=float)
        if not (i.shape == j.shape == w.shape) or np.any(i==j):
            raise ValueError('Invalid edge list')
        if np.any(i<0) or np.any(j<0) or np.any(i>=n) or np.any(j>=n):
            raise ValueError('Invalid vertex index')
        # Canonicalize orientation and reject duplicate undirected edges.
        u,v=np.minimum(i,j),np.maximum(i,j)
        order=np.lexsort((v,u)); u,v,w=u[order],v[order],w[order]
        if np.any((u[1:]==u[:-1]) & (v[1:]==v[:-1])):
            raise ValueError('Duplicate undirected edges')
        return cls(sparse.csr_matrix((np.r_[w,w], (np.r_[u,v],np.r_[v,u])),shape=(n,n)))

    @classmethod
    def from_gset(cls, path):
        with open(path,encoding='ascii') as f:
            n,m=map(int,f.readline().split())
            a=np.loadtxt(f,ndmin=2)
        if a.shape!=(m,3) or not np.all(a[:,:2]==np.floor(a[:,:2])):
            raise ValueError('Header/edge list mismatch')
        return cls.from_edges(n,a[:,0].astype(int)-1,a[:,1].astype(int)-1,a[:,2])

    @classmethod
    def from_matrix_market(cls, path):
        return cls(io.mmread(path))
