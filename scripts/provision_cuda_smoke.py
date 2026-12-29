"""Standalone Windows CUDA smoke test; deliberately independent of solver branches."""
import os
import sys
import json
from pathlib import Path
from importlib import metadata

prefix = Path(os.environ["CONDA_PREFIX"]).resolve()
assert Path(sys.prefix).resolve() == prefix, "Wrong interpreter"
handles = []
for directory in (prefix / "Library/bin", prefix / "Library/usr/bin",
                  prefix / "Library/mingw-w64/bin", prefix / "Scripts", prefix):
    if directory.is_dir():
        handles.append(os.add_dll_directory(str(directory)))
print("Python:", sys.version, flush=True)
print("Conda prefix:", prefix, flush=True)
for name in ("numba", "numba-cuda", "cuda-bindings", "cuda-core", "numpy"):
    try:
        print(name, metadata.version(name), flush=True)
    except metadata.PackageNotFoundError:
        print(name, "not installed", flush=True)
import numpy as np
import scipy
import psutil
from numba import cuda, get_num_threads

assert len(psutil.Process().cpu_affinity()) >= 32
assert get_num_threads() == 32
assert not cuda.config.ENABLE_CUDASIM, "Physical GPU required"
assert cuda.is_available(), "CUDA unavailable"
context = cuda.current_context()
print("Physical device:", context.device.name, context.device.compute_capability, flush=True)
print("CUDA memory:", context.get_memory_info(), flush=True)


@cuda.jit
def increment(values):
    i = cuda.grid(1)
    if i < values.size:
        values[i] += 1


values = np.arange(128, dtype=np.int32)
device = cuda.to_device(values)
increment[4, 32](device)
cuda.synchronize()
np.testing.assert_array_equal(device.copy_to_host(), values + 1)
print("Physical CUDA kernel passed.", flush=True)
