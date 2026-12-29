# Central Windows VM provisioning

This infrastructure workflow is maintained on main, independently of the numerical experiment branches. It does not install main's historical solver package, change a protocol, download graphs, launch experiments, or publish numerical results.

Install Miniforge3 once, using the Windows user that owns the runner. In Actions select **Provision Windows experiment environments**, Run workflow, main, and enter all or comma-separated runner labels (e.g. 13,03). A push changing the provisioning files also triggers all eight registered labels. Jobs run independently; one failure does not cancel the others.

The script locates existing Conda installations, preserves an existing hyperplane-sweep environment, or creates a new per-user prefix. It installs the dependency-only CUDA recipe in configs/hardware/environment.windows-cuda.yml. It never deletes an existing environment, modifies base Conda, installs Miniforge itself or changes the system NVIDIA driver. It aborts if multiple project prefixes are found. No browser GitHub login or administrator access is required. Offline runners remain queued until GitHub schedules them.

Each job exports package inventories and tests a real physical CUDA kernel, including compilation, device launch, synchronization and numerical copy-back. Success requires the explicit smoke-test marker. The selected experiment branch must still be checked out at its frozen SHA and its package installed using that branch's approved instructions before production. Dependency resolution is not an exact shared lock. Compare and freeze the validated reference Conda/pip inventory and verify the campaign-specific release gates before running graphs.

## Known blocker

The feature-branch G1 pilot run 52467363201 failed on VM 13 when importing cuda.core's _rt DLL. A preceding multiline PowerShell python -c step returned success without printing its expected device output; that is not evidence of a working GPU. The standalone smoke script avoids that invocation pattern and provides a fail-closed test. The recipe retains the feature branch's Python 3.12, Numba CUDA 0.30.4 and CUDA 13.2 choices; successful installation or GPU detection alone does not prove the DLL issue is fixed.
