"""Exercise CUDA kernels under Numba's simulator without claiming GPU speed."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _run_simulator_script(root: Path, script: str) -> None:
    env = os.environ.copy()
    env["NUMBA_ENABLE_CUDASIM"] = "1"
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["NUMBA_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", script], cwd=root, env=env,
        text=True, capture_output=True, timeout=90,
    )
    assert completed.returncode == 0, (
        f"CUDA simulator subprocess failed.\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


def test_cuda_color_class_kernel_matches_cpu_in_numba_simulator():
    root = Path(__file__).resolve().parents[1]
    script = r'''
import numpy as np
from hyperplane_sweep import Graph
from hyperplane_sweep.eva.coloring import color_groups
from hyperplane_sweep.eva.cpu_backend import update_rows
from hyperplane_sweep.eva.cuda_backend import CUDABackend
from hyperplane_sweep.objective import factor_objective

graph = Graph.from_edges(
    6,
    np.array([0, 0, 1, 1, 2, 2]),
    np.array([3, 4, 4, 5, 3, 5]),
    np.array([1.0, -2.0, 3.0, 0.5, 1.25, -0.75]),
)
rng = np.random.default_rng(5)
initial = rng.normal(size=(graph.n, 4)).astype(np.float32)
initial /= np.linalg.norm(initial, axis=1)[:, None]
cpu_factor = initial.copy()
cuda_factor = initial.copy()
colors = color_groups(graph)
cpu_cosine = 1.0
for rows in colors:
    cpu_cosine = min(cpu_cosine, update_rows(
        graph.adjacency.indptr, graph.adjacency.indices,
        graph.adjacency.data, cpu_factor, rows))
backend = CUDABackend(workspace_bytes=1024 * 1024)
backend.begin_sweep(graph.adjacency, cuda_factor, colors)
cuda_cosine = 1.0
for rows in colors:
    cuda_cosine = min(cuda_cosine, backend.update(graph.adjacency, cuda_factor, rows))
backend.end_sweep(cuda_factor)
np.testing.assert_allclose(cuda_factor, cpu_factor, rtol=0.0, atol=1e-7)
np.testing.assert_allclose(cuda_cosine, cpu_cosine, rtol=1e-7, atol=1e-7)
np.testing.assert_allclose(np.linalg.norm(cuda_factor, axis=1), 1.0, rtol=0.0, atol=1e-6)
assert factor_objective(graph, cuda_factor) >= factor_objective(graph, initial)
'''
    _run_simulator_script(root, script)



def test_eva_solver_cuda_backend_lifecycle_hooks(monkeypatch):
    import numpy as np
    from hyperplane_sweep import Graph, EVAConfig
    from hyperplane_sweep.eva import cuda_backend, solver
    from hyperplane_sweep.eva.cpu_backend import update_rows

    calls = {"begin": 0, "update": 0, "end": 0}

    class SimulatedLifecycleBackend:
        def __init__(self, workspace_bytes):
            self.workspace_bytes = workspace_bytes

        def begin_sweep(self, adjacency, factor, color_groups):
            calls["begin"] += 1

        def update(self, adjacency, factor, rows):
            calls["update"] += 1
            return update_rows(
                adjacency.indptr, adjacency.indices, adjacency.data, factor, rows
            )

        def end_sweep(self, factor):
            calls["end"] += 1

    monkeypatch.setattr(cuda_backend, "CUDABackend", SimulatedLifecycleBackend)
    graph = Graph.from_edges(
        6, np.array([0, 0, 1, 1, 2, 2]),
        np.array([3, 4, 4, 5, 3, 5]), np.ones(6),
    )
    _, state = solver.solve_eva(
        graph, np.random.default_rng(7),
        EVAConfig(backend="cuda", min_sweeps=5, max_sweeps=100,
                  objective_window=3, cuda_workspace_bytes=1024 * 1024),
    )
    assert state["stop_reason"] == "converged"
    assert calls["begin"] == state["sweep"]
    assert calls["end"] == state["sweep"]
    assert calls["update"] >= calls["begin"]
