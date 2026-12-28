import numpy as np

from hyperplane_sweep.benchmarks.visualization import (
    median_iteration_plot, median_cpu_plot, median_plot,
)


def test_iteration_cpu_and_wall_convergence_plots(tmp_path):
    y = np.tile(np.asarray([80.0, 82.0, 83.0]), (6, 1))
    iterations = np.asarray([0, 1, 2])
    cpu_seconds = np.asarray([0.0, 0.05, 0.2])
    wall_seconds = np.asarray([0.0, 0.1, 0.5])

    median_iteration_plot(iterations, y, tmp_path / "iterations")
    median_cpu_plot(cpu_seconds, y, tmp_path / "cpu")
    median_plot(wall_seconds, y, "gset", tmp_path / "wall")

    for name in ("iterations", "cpu", "wall"):
        assert (tmp_path / f"{name}.pdf").is_file()
        assert (tmp_path / f"{name}.png").is_file()
