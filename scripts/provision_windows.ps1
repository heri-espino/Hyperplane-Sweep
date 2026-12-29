param(
    [Parameter(Mandatory=$true)][string]$ExpectedHost,
    [Parameter(Mandatory=$true)][string]$EvidenceDir
)
$ErrorActionPreference = "Stop"
if ($env:COMPUTERNAME -ine $ExpectedHost) { throw "Unexpected host: $env:COMPUTERNAME" }
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
New-Item -ItemType Directory -Force -Path $EvidenceDir | Out-Null
$env:CONDA_DEFAULT_CHANNELS = "https://conda.anaconda.org/conda-forge"
$env:CONDA_ALWAYS_YES = "true"
$env:CONDA_DLL_SEARCH_MODIFICATION_ENABLE = "1"
$env:NUMBA_NUM_THREADS = "32"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
# Prefer known per-user Miniforge installations; discover older Conda too.
$candidates = @()
foreach ($base in @($env:USERPROFILE,$env:LOCALAPPDATA,$env:ProgramData)) {
    if ($base) {
        foreach ($name in @("miniforge3","miniconda3","anaconda3")) {
            $candidates += (Join-Path $base "$name\condabin\conda.bat")
        }
    }
}
if ($env:CONDA_BAT) { $candidates += $env:CONDA_BAT }
$pathConda = Get-Command conda.bat -ErrorAction SilentlyContinue
if ($pathConda) { $candidates += $pathConda.Source }
$installations = @($candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -Unique)
if (-not $installations) { throw "Conda not visible to the runner account. Finish the per-user Miniforge installation; no base installer or driver changes are attempted." }
# Find an existing environment across discovered installations before creating one.
$found = @()
foreach ($candidate in $installations) {
    $raw = & $candidate env list --json
    if ($LASTEXITCODE -ne 0) { Write-Warning "Could not enumerate environments from $candidate"; continue }
    $listing = ($raw -join [Environment]::NewLine) | ConvertFrom-Json
    foreach ($p in @($listing.envs | Where-Object { (Split-Path $_ -Leaf) -ieq "hyperplane-sweep" -and (Test-Path -LiteralPath (Join-Path $_ "conda-meta")) })) {
        $found += [pscustomobject]@{Conda=$candidate;Prefix=$p}
    }
}
$unique = @($found | Group-Object -Property Prefix)
if ($unique.Count -gt 1) { throw "Multiple project environments found; resolve the ambiguity before provisioning." }
$recipe = Join-Path $root "configs\hardware\environment.windows-cuda.yml"
if ($unique.Count -eq 1) {
    $conda = $unique[0].Group[0].Conda
    $prefix = $unique[0].Group[0].Prefix
    Write-Host "Preserving existing project environment: $prefix"
    # Save prior inventory; never delete/recreate the environment or prune packages.
    & $conda list --explicit --prefix $prefix | Set-Content -Encoding UTF8 (Join-Path $EvidenceDir "before-conda.txt")
    if ($LASTEXITCODE -ne 0) { throw "Could not capture existing Conda inventory" }
    & $conda env update --prefix $prefix --file $recipe
    if ($LASTEXITCODE -ne 0) { throw "Conda environment update failed." }
} else {
    $conda = $installations[0]
    $prefix = Join-Path $env:LOCALAPPDATA "Hyperplane-Sweep\envs\hyperplane-sweep"
    if (Test-Path -LiteralPath $prefix) { throw "Existing unregistered prefix; refusing to overwrite it: $prefix" }
    & $conda env create --prefix $prefix --file $recipe
    if ($LASTEXITCODE -ne 0) { throw "Conda environment creation failed." }
}
$env:HYPERPLANE_SWEEP_CONDA_BAT = $conda
# Git must work inside the same non-admin environment as the publisher.
$gitVersion = & $conda run --no-capture-output --prefix $prefix git --version
if ($LASTEXITCODE -ne 0 -or -not ($gitVersion -match '^git version ')) { throw "Git unavailable inside project Conda environment." }
$gitVersion | Tee-Object -FilePath (Join-Path $EvidenceDir "git-version.txt")
& $conda list --explicit --prefix $prefix | Set-Content -Encoding UTF8 (Join-Path $EvidenceDir "conda-explicit.txt")
if ($LASTEXITCODE -ne 0) { throw "Conda lock export failed." }
& $conda run --no-capture-output --prefix $prefix python -m pip freeze | Set-Content -Encoding UTF8 (Join-Path $EvidenceDir "pip-freeze.txt")
if ($LASTEXITCODE -ne 0) { throw "Pip inventory export failed." }
$smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($smi) { $smiPath = $smi.Source } else { $smiPath = Join-Path $env:SystemRoot "System32\nvidia-smi.exe" }
if (-not (Test-Path -LiteralPath $smiPath)) { $smiPath = Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe" }
if (-not (Test-Path -LiteralPath $smiPath)) { throw "System NVIDIA driver utility is missing; administrator/IT intervention may be needed." }
& $smiPath --query-gpu=name,memory.total,driver_version --format=csv,noheader | Tee-Object -FilePath (Join-Path $EvidenceDir "gpu.txt")
if ($LASTEXITCODE -ne 0) { throw "NVIDIA driver query failed." }
# Execute a file, not a PowerShell multiline python -c argument: the latter
# previously returned success without producing the expected CUDA probe output.
& $conda run --no-capture-output --prefix $prefix python -u (Join-Path $PSScriptRoot "provision_cuda_smoke.py") | Tee-Object -FilePath (Join-Path $EvidenceDir "cuda-smoke.txt")
if ($LASTEXITCODE -ne 0) { throw "Physical CUDA smoke test failed." }
if (-not (Select-String -Quiet -SimpleMatch "Physical CUDA kernel passed." (Join-Path $EvidenceDir "cuda-smoke.txt"))) { throw "CUDA success marker missing." }
Write-Host "Provisioned and physically validated $ExpectedHost; no benchmark executed."
