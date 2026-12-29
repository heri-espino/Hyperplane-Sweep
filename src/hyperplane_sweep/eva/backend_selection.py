"""Physical-NVIDIA-GPU preflight for production EVA execution.

Production campaigns require CUDA and never fall back to CPU or hybrid EVA.
An explicit CPU configuration remains available only to low-level unit tests
and development code that calls the numerical solver directly.
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from .windows_dll import configure_conda_dll_search


CUDA_REQUIRED_MESSAGE = (
    "Production EVA requires a physical, compatible NVIDIA CUDA GPU. "
    "No experiment was started. Install the CUDA-enabled project environment, "
    "verify the NVIDIA driver, and retry. CPU fallback is disabled."
)


def _device_name(device) -> str:
    value = getattr(device, "name", "unknown NVIDIA device")
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def require_physical_cuda() -> dict:
    """Require an initialized physical CUDA device and return its inventory.

    This device-only preflight is intentionally run before production campaign
    input fetching, output creation, or graph execution. Per-graph VRAM sizing
    is performed separately by :func:`_cuda_preflight`.
    """
    try:
        configure_conda_dll_search()
        from numba import cuda
    except Exception as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(f"{CUDA_REQUIRED_MESSAGE} CUDA Python support could not be imported: {exc}") from exc

    if bool(getattr(cuda.config, "ENABLE_CUDASIM", False)):
        raise RuntimeError(f"{CUDA_REQUIRED_MESSAGE} Numba's CUDA simulator is not a physical GPU.")
    try:
        if not bool(cuda.is_available()):
            raise RuntimeError("Numba reports that CUDA is unavailable.")
        context = cuda.current_context()
        free_bytes, total_bytes = context.get_memory_info()
        device = context.device
    except Exception as exc:
        raise RuntimeError(f"{CUDA_REQUIRED_MESSAGE} CUDA initialization failed: {type(exc).__name__}: {exc}") from exc

    if int(total_bytes) <= 0 or int(free_bytes) < 0:
        raise RuntimeError(f"{CUDA_REQUIRED_MESSAGE} The CUDA runtime returned invalid device-memory information.")
    return {
        "cuda_available": True,
        "cuda_is_physical": True,
        "device_name": _device_name(device),
        "free_device_bytes": int(free_bytes),
        "total_device_bytes": int(total_bytes),
        "compute_capability": str(getattr(device, "compute_capability", "unknown")),
    }


def _cuda_preflight(graph, config):
    device = require_physical_cuda()
    rank = int(config.rank or graph.n)
    dtype = np.dtype(config.dtype)
    adjacency = graph.adjacency
    factor_bytes = int(graph.n * rank * dtype.itemsize)
    graph_bytes = int((graph.n + 1) * 8 + adjacency.indices.size * 4 + adjacency.data.size * 8)
    bytes_per_row = rank * 8
    workspace_bytes = int(config.cuda_workspace_bytes)
    if bytes_per_row > workspace_bytes:
        raise MemoryError("one local-field row exceeds the configured CUDA workspace")
    estimated_workspace = workspace_bytes + (workspace_bytes // max(1, bytes_per_row)) * 12
    estimated = factor_bytes + graph_bytes + estimated_workspace
    free_bytes = int(device["free_device_bytes"])
    total_bytes = int(device["total_device_bytes"])
    reserve = max(256 * 1024 * 1024, int(0.15 * total_bytes))
    return {
        **device,
        "cuda_preflight": "passed" if estimated + reserve <= free_bytes else "insufficient_vram",
        "estimated_device_bytes": int(estimated),
        "safety_reserve_bytes": int(reserve),
    }


def select_eva_backend(graph, config):
    """Select CUDA for production; allow explicit CPU only for dev/unit use."""
    requested = config.backend
    if requested == "cpu":
        if bool(getattr(config, "require_cuda", True)):
            raise RuntimeError(
                "CPU EVA is not permitted by the production protocol. "
                "Production campaigns require CUDA and do not fall back."
            )
        return config, {
            "requested_backend": "cpu",
            "selected_backend": "cpu",
            "selection_reason": "explicit_low_level_development_or_unit_test_only",
            "production_allowed": False,
            "cuda_available": None,
            "cuda_preflight": "not_run",
        }

    if requested != "cuda":
        raise RuntimeError(
            f"Unsupported production EVA backend {requested!r}. Only physical CUDA is allowed; "
            "automatic CPU fallback and the experimental hybrid backend are disabled."
        )

    try:
        preflight = _cuda_preflight(graph, config)
    except Exception as exc:
        raise RuntimeError(
            f"{CUDA_REQUIRED_MESSAGE} Graph-specific CUDA preflight failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    if preflight["cuda_preflight"] != "passed":
        required = int(preflight["estimated_device_bytes"] + preflight["safety_reserve_bytes"])
        available = int(preflight["free_device_bytes"])
        raise RuntimeError(
            f"{CUDA_REQUIRED_MESSAGE} Insufficient free VRAM for this graph/rank: "
            f"estimated requirement including safety reserve={required} bytes; free={available} bytes. "
            "The rank, precision and backend will not be changed automatically."
        )

    return config, {
        "requested_backend": "cuda",
        "selected_backend": "cuda",
        "selection_reason": "physical NVIDIA CUDA device and graph-specific VRAM preflight passed",
        "production_allowed": True,
        "cuda_preflight": preflight["cuda_preflight"],
        "device_name": preflight["device_name"],
        "compute_capability": preflight["compute_capability"],
        "free_device_bytes": preflight["free_device_bytes"],
        "total_device_bytes": preflight["total_device_bytes"],
        "estimated_device_bytes": preflight["estimated_device_bytes"],
        "safety_reserve_bytes": preflight["safety_reserve_bytes"],
    }
