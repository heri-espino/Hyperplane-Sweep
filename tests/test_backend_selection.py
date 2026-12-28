import pytest
from numba import cuda

from hyperplane_sweep import Graph, EVAConfig
from hyperplane_sweep.eva.backend_selection import (
    require_physical_cuda, select_eva_backend, CUDA_REQUIRED_MESSAGE,
)


def tiny_graph():
    return Graph.from_edges(4, [0, 0, 1, 2], [1, 2, 3, 3], [1.0, 1.0, 1.0, 1.0])


def fake_device():
    return type("Device", (), {"name": b"Test NVIDIA GPU", "compute_capability": (8, 9)})()


def test_physical_cuda_is_mandatory_when_unavailable(monkeypatch):
    monkeypatch.setattr(cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="physical, compatible NVIDIA CUDA GPU"):
        require_physical_cuda()
    with pytest.raises(RuntimeError, match="physical, compatible NVIDIA CUDA GPU"):
        select_eva_backend(tiny_graph(), EVAConfig(backend="cuda", rank=2))


def test_cuda_simulator_is_not_accepted_as_production_gpu(monkeypatch):
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda.config, "ENABLE_CUDASIM", True)
    with pytest.raises(RuntimeError, match="simulator is not a physical GPU"):
        require_physical_cuda()


def test_cuda_backend_passes_physical_device_and_vram_preflight(monkeypatch):
    context = type("Context", (), {
        "get_memory_info": lambda self: (16 * 1024**3, 24 * 1024**3),
        "device": fake_device(),
    })()
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "current_context", lambda: context)
    monkeypatch.setattr(cuda.config, "ENABLE_CUDASIM", False)
    config, receipt = select_eva_backend(tiny_graph(), EVAConfig(backend="cuda", rank=2))
    assert config.backend == "cuda"
    assert receipt["selected_backend"] == "cuda"
    assert receipt["production_allowed"] is True
    assert receipt["cuda_preflight"] == "passed"
    assert receipt["device_name"] == "Test NVIDIA GPU"


def test_insufficient_vram_is_a_hard_failure_without_fallback(monkeypatch):
    context = type("Context", (), {
        "get_memory_info": lambda self: (64 * 1024**2, 8 * 1024**3),
        "device": fake_device(),
    })()
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "current_context", lambda: context)
    monkeypatch.setattr(cuda.config, "ENABLE_CUDASIM", False)
    with pytest.raises(RuntimeError, match="Insufficient free VRAM"):
        select_eva_backend(tiny_graph(), EVAConfig(backend="cuda", rank=2))


def test_cpu_eva_is_only_available_for_explicit_low_level_development():
    config, receipt = select_eva_backend(
        tiny_graph(), EVAConfig(backend="cpu", rank=2, require_cuda=False)
    )
    assert config.backend == "cpu"
    assert receipt["production_allowed"] is False
    with pytest.raises(RuntimeError, match="not permitted by the production protocol"):
        select_eva_backend(tiny_graph(), EVAConfig(backend="cpu", rank=2, require_cuda=True))


@pytest.mark.parametrize("backend", ["auto", "hybrid"])
def test_non_cuda_backends_are_rejected_for_production(backend):
    with pytest.raises(RuntimeError, match="Only physical CUDA is allowed"):
        select_eva_backend(tiny_graph(), EVAConfig(backend=backend, rank=2))


def test_eva_config_defaults_to_cuda_and_mandatory_gpu():
    config = EVAConfig()
    assert config.backend == "cuda"
    assert config.require_cuda is True
