"""Physical CUDA compile, launch, synchronize and device-to-host round trip."""
from hyperplane_sweep.eva.windows_dll import configure_conda_dll_search
from hyperplane_sweep.eva.backend_selection import require_physical_cuda

configure_conda_dll_search()
print(require_physical_cuda(), flush=True)

import numpy as np
from numba import cuda


@cuda.jit
def increment(values):
    i = cuda.grid(1)
    if i < values.size:
        values[i] += 1


values = np.arange(32, dtype=np.int32)
device = cuda.to_device(values)
increment[1, 32](device)
cuda.synchronize()
np.testing.assert_array_equal(device.copy_to_host(), values + 1)
print("Physical CUDA kernel smoke test passed.", flush=True)
