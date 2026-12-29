param(
    [Parameter(Mandatory = $true)]
    [string]$CondaBat,
    [Parameter(Mandatory = $true)]
    [string]$EnvironmentPrefix
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $CondaBat)) {
    throw "Conda executable was not found: $CondaBat"
}
if (-not (Test-Path -LiteralPath $EnvironmentPrefix)) {
    throw "The existing Conda environment prefix was not found: $EnvironmentPrefix"
}

$env:CONDA_DEFAULT_CHANNELS = "https://conda.anaconda.org/conda-forge"
$env:CONDA_ALWAYS_YES = "true"
$env:CONDA_DLL_SEARCH_MODIFICATION_ENABLE = "1"

# Remove only PyPI-managed CUDA packages left by the former [cuda] pip extra.
# Conda-managed distributions are deliberately retained.
$installerProbe = @'
import importlib.metadata as metadata

names = ("numba-cuda", "cuda-bindings", "cuda-core", "cuda-pathfinder")
pip_managed = []
for name in names:
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        continue
    installer = (distribution.read_text("INSTALLER") or "").strip().lower()
    if installer == "pip":
        pip_managed.append(name)
print(" ".join(pip_managed))
'@

$pipCudaPackages = & $CondaBat run --no-capture-output --prefix $EnvironmentPrefix python -c $installerProbe
if ($LASTEXITCODE -ne 0) {
    throw "Could not inspect CUDA package installers in the existing Conda environment."
}
$pipCudaPackages = [string]::Join(" ", @($pipCudaPackages)).Trim()
if ($pipCudaPackages) {
    $packageNames = $pipCudaPackages -split '\s+'
    Write-Host "Removing stale PyPI-managed CUDA packages from the Conda environment: $pipCudaPackages"
    & $CondaBat run --no-capture-output --prefix $EnvironmentPrefix python -m pip uninstall -y @packageNames
    if ($LASTEXITCODE -ne 0) {
        throw "Could not remove the stale PyPI-managed CUDA packages."
    }
} else {
    Write-Host "No stale PyPI-managed CUDA packages were found."
}

$environmentFile = Join-Path $PSScriptRoot "..\environment.pcag103a13.yml"
$environmentFile = (Resolve-Path -LiteralPath $environmentFile).Path
Write-Host "Updating the existing Conda environment from $environmentFile"
& $CondaBat env update --prefix $EnvironmentPrefix --file $environmentFile
if ($LASTEXITCODE -ne 0) {
    throw "PCAG103A-13 Conda environment update failed."
}

& $CondaBat run --no-capture-output --prefix $EnvironmentPrefix python -c "import importlib.metadata as m; print('numba-cuda=' + m.version('numba-cuda')); print('cuda-bindings=' + m.version('cuda-bindings'))"
if ($LASTEXITCODE -ne 0) {
    throw "The Conda-managed Numba CUDA packages could not be verified."
}
