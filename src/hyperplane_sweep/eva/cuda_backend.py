"""Color-class-parallel CUDA backend for EVA.

Each color class is an independent set. One CUDA block is assigned to each
vertex row in a class; block threads cooperate over embedding coordinates.
The factor and CSR graph remain resident on the device across sweeps. Workspace
is bounded by ``workspace_bytes`` and large color classes are processed in
independent chunks.

The backend requires an NVIDIA device and a working Numba CUDA target. It
never silently falls back to CPU. CUDA-simulator tests validate kernel logic,
not physical-GPU performance or numerical parity on production hardware.
"""
from __future__ import annotations

import math
import numpy as np
from .windows_dll import configure_conda_dll_search

configure_conda_dll_search()
from numba import cuda, float64


_THREADS = 256


@cuda.jit
def _compute_local_fields(indptr, indices, weights, factor, rows, fields, n_rows, rank):
    row_pos = cuda.blockIdx.x
    lane = cuda.threadIdx.x
    if row_pos < n_rows:
        vertex = rows[row_pos]
        for dim in range(lane, rank, cuda.blockDim.x):
            value = 0.0
            for edge in range(indptr[vertex], indptr[vertex + 1]):
                neighbor = indices[edge]
                value += weights[edge] * factor[neighbor, dim]
            fields[row_pos, dim] = value


@cuda.jit
def _normalize_and_update(factor, rows, fields, cosines, n_rows, rank):
    row_pos = cuda.blockIdx.x
    lane = cuda.threadIdx.x
    if row_pos >= n_rows:
        return

    # The launch always uses exactly 256 threads, matching these shared arrays.
    sum_h = cuda.shared.array(shape=_THREADS, dtype=float64)
    sum_old = cuda.shared.array(shape=_THREADS, dtype=float64)
    sum_dot = cuda.shared.array(shape=_THREADS, dtype=float64)

    vertex = rows[row_pos]
    local_h = 0.0
    local_old = 0.0
    local_dot = 0.0
    for dim in range(lane, rank, cuda.blockDim.x):
        h = fields[row_pos, dim]
        old = factor[vertex, dim]
        local_h += h * h
        local_old += old * old
        local_dot -= old * h

    sum_h[lane] = local_h
    sum_old[lane] = local_old
    sum_dot[lane] = local_dot
    cuda.syncthreads()

    stride = cuda.blockDim.x // 2
    while stride > 0:
        if lane < stride:
            sum_h[lane] += sum_h[lane + stride]
            sum_old[lane] += sum_old[lane + stride]
            sum_dot[lane] += sum_dot[lane + stride]
        cuda.syncthreads()
        stride //= 2

    norm_h = math.sqrt(sum_h[0])
    norm_old = math.sqrt(sum_old[0])
    if lane == 0:
        if norm_h <= 1e-15 or norm_old <= 1e-15:
            cosines[row_pos] = 1.0
        else:
            cosine = sum_dot[0] / (norm_h * norm_old)
            cosines[row_pos] = min(1.0, max(-1.0, cosine))
    cuda.syncthreads()

    if norm_h > 1e-15:
        for dim in range(lane, rank, cuda.blockDim.x):
            factor[vertex, dim] = -fields[row_pos, dim] / norm_h


class CUDABackend:
    """GPU-resident EVA updates parallelized over vertices and rank entries.

    ``workspace_bytes`` bounds the local-field staging buffer. The factor and
    graph CSR arrays are resident on the GPU for a complete EVA solve. If the
    required allocation plus a safety reserve does not fit, initialization
    raises ``MemoryError``; callers must explicitly choose another backend.
    """

    def __init__(self, workspace_bytes: int = 128 * 1024 * 1024):
        if workspace_bytes < 1024 * 1024:
            raise ValueError("CUDA workspace_bytes must be at least 1 MiB")
        self.workspace_bytes = int(workspace_bytes)
        self._initialized = False
        self._factor = None
        self._fields = None
        self._rows = None
        self._cosines = None
        self._indptr = None
        self._indices = None
        self._weights = None
        self._chunk_rows = 0
        self._rank = 0
        self._dtype = None
        self._sweep_start_event = None
        self._sweep_end_event = None
        self._last_sweep_device_ns = 0

    @staticmethod
    def available() -> bool:
        """Return whether a physical CUDA device is available."""
        try:
            return bool(cuda.is_available())
        except Exception:
            return False

    def _ensure_initialized(self, adjacency, factor, max_color_rows: int):
        if self._initialized:
            if factor.shape[1] != self._rank or factor.dtype != self._dtype:
                raise ValueError("CUDA backend cannot change factor rank or dtype during a solve")
            return
        if not cuda.is_available():
            raise RuntimeError(
                "CUDA backend requested, but no usable NVIDIA CUDA device is available. "
                "Install the CUDA extra and verify the NVIDIA driver; no CPU fallback is performed."
            )
        n, rank = factor.shape
        if n > np.iinfo(np.int32).max:
            raise ValueError("CUDA backend currently requires fewer than 2^31 vertices")
        if factor.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("CUDA backend supports float32 or float64 factors")

        indptr_host = np.asarray(adjacency.indptr, dtype=np.int64)
        indices_host = np.asarray(adjacency.indices, dtype=np.int32)
        weights_host = np.asarray(adjacency.data, dtype=np.float64)
        largest_class = max(1, int(max_color_rows))
        bytes_per_field_row = rank * np.dtype(np.float64).itemsize
        if bytes_per_field_row > self.workspace_bytes:
            raise MemoryError(
                f"One CUDA local-field row requires {bytes_per_field_row:,} bytes, "
                f"exceeding the configured {self.workspace_bytes:,}-byte workspace."
            )
        chunk_rows = max(1, min(largest_class, self.workspace_bytes // bytes_per_field_row))
        workspace = chunk_rows * bytes_per_field_row + chunk_rows * (4 + 8)
        factor_bytes = int(factor.nbytes)
        graph_bytes = int(indptr_host.nbytes + indices_host.nbytes + weights_host.nbytes)
        estimated = factor_bytes + graph_bytes + workspace

        # Skip physical-memory queries only under Numba's explicit CUDA simulator.
        if not bool(getattr(cuda.config, "ENABLE_CUDASIM", False)):
            try:
                free_bytes, total_bytes = cuda.current_context().get_memory_info()
                reserve = max(256 * 1024 * 1024, int(0.15 * total_bytes))
                if estimated + reserve > free_bytes:
                    raise MemoryError(
                        "CUDA EVA preflight failed: estimated factor, graph and workspace "
                        f"require {estimated:,} bytes plus a {reserve:,}-byte safety reserve, "
                        f"but only {free_bytes:,} bytes are free. Production execution stops; "
                        "rank, precision and backend are never changed automatically."
                    )
            except MemoryError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Unable to query CUDA memory before EVA allocation: {exc}") from exc

        self._indptr = cuda.to_device(indptr_host)
        self._indices = cuda.to_device(indices_host)
        self._weights = cuda.to_device(weights_host)
        self._factor = cuda.to_device(np.asarray(factor))
        self._chunk_rows = int(chunk_rows)
        self._rank = int(rank)
        self._dtype = factor.dtype
        self._fields = cuda.device_array((self._chunk_rows, rank), dtype=np.float64)
        self._rows = cuda.device_array(self._chunk_rows, dtype=np.int32)
        self._cosines = cuda.device_array(self._chunk_rows, dtype=np.float64)
        self._initialized = True

    def begin_sweep(self, adjacency, factor, color_groups):
        """Initialize device state and start CUDA-event timing for this sweep."""
        largest = max((len(rows) for rows in color_groups), default=1)
        self._ensure_initialized(adjacency, factor, largest)
        self._last_sweep_device_ns = 0
        if not bool(getattr(cuda.config, "ENABLE_CUDASIM", False)):
            try:
                if self._sweep_start_event is None:
                    self._sweep_start_event = cuda.event(timing=True)
                    self._sweep_end_event = cuda.event(timing=True)
                self._sweep_start_event.record()
            except Exception as exc:
                raise RuntimeError(f"Unable to start CUDA event timing for EVA sweep: {exc}") from exc

    def update(self, adjacency, factor, rows):
        """Update one independent color class and return its maximum row cosine."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return 1.0
        if not self._initialized:
            self._ensure_initialized(adjacency, factor, len(rows))
        if rows.min() < 0 or rows.max() >= factor.shape[0]:
            raise ValueError("Color-class row index is outside the factor")

        lowest_cosine = 1.0
        for offset in range(0, len(rows), self._chunk_rows):
            chunk = np.asarray(rows[offset:offset + self._chunk_rows], dtype=np.int32)
            count = len(chunk)
            self._rows[:count].copy_to_device(chunk)
            _compute_local_fields[count, _THREADS](
                self._indptr, self._indices, self._weights, self._factor,
                self._rows, self._fields, count, self._rank,
            )
            _normalize_and_update[count, _THREADS](
                self._factor, self._rows, self._fields, self._cosines,
                count, self._rank,
            )
            values = self._cosines[:count].copy_to_host()
            if len(values):
                lowest_cosine = min(lowest_cosine, float(np.min(values)))
        return lowest_cosine

    def end_sweep(self, factor):
        """Return CUDA-stream elapsed time (ns), then copy the factor to host.

        CUDA event time covers device work enqueued during color updates,
        including kernels and row/cosine transfers. The final full-factor
        device-to-host copy is deliberately outside the GPU-kernel interval;
        its cost remains included in sweep wall time.
        """
        if not self._initialized:
            raise RuntimeError("CUDA sweep ended before backend initialization")
        if self._sweep_start_event is not None:
            try:
                self._sweep_end_event.record()
                self._sweep_end_event.synchronize()
                elapsed_ms = cuda.event_elapsed_time(
                    self._sweep_start_event, self._sweep_end_event
                )
                self._last_sweep_device_ns = max(0, int(round(float(elapsed_ms) * 1e6)))
            except Exception as exc:
                raise RuntimeError(f"Unable to measure CUDA EVA sweep time: {exc}") from exc
        self._factor.copy_to_host(factor)
        return int(self._last_sweep_device_ns)
