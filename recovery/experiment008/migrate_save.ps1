param(
    [Parameter(Mandatory = $true)][ValidatePattern('^\d{2}$')][string]$Label,
    [Parameter(Mandatory = $true)][string]$RepositoryRoot,
    [string]$UserProfile = $env:USERPROFILE,
    [string]$LocalAppData = $env:LOCALAPPDATA,
    [string]$SaveRoot
)

$ErrorActionPreference = "Stop"

if (-not $SaveRoot) {
    $SaveRoot = Join-Path $UserProfile "Hyperplane-Sweep\save"
}
$RepositoryRoot = [IO.Path]::GetFullPath($RepositoryRoot)
$UserProfile = [IO.Path]::GetFullPath($UserProfile)
$LocalAppData = [IO.Path]::GetFullPath($LocalAppData)
$SaveRoot = [IO.Path]::GetFullPath($SaveRoot)

if ($Label -eq "13") { throw "PCAG103A-13 is retired and excluded." }
if ($SaveRoot.StartsWith($LocalAppData.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw "The experiment save root must be outside LocalAppData."
}
if ($SaveRoot.StartsWith($RepositoryRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw "The experiment save root must be outside the repository checkout."
}
if (-not $SaveRoot.StartsWith($UserProfile.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw "The experiment save root must be under the runner user's profile."
}

function Assert-NoReparsePoints([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { return }
    $rootItem = Get-Item -LiteralPath $Path -Force
    if ($rootItem.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw "Refusing to migrate a reparse-point directory: $Path"
    }
    $links = @(Get-ChildItem -LiteralPath $Path -Recurse -Force -ErrorAction Stop |
        Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })
    if ($links.Count -gt 0) {
        throw "Refusing to migrate a directory containing reparse points: $($links[0].FullName)"
    }
}

function Move-DirectorySafely([string]$Source, [string]$Destination) {
    $Source = [IO.Path]::GetFullPath($Source)
    $Destination = [IO.Path]::GetFullPath($Destination)
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        return @{ source_present = $false; files = 0; operation = "source_absent" }
    }

    Assert-NoReparsePoints $Source
    $sourceRoot = [IO.Path]::GetPathRoot($Source)
    $destinationRoot = [IO.Path]::GetPathRoot($Destination)
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null

    if (-not (Test-Path -LiteralPath $Destination) -and
        $sourceRoot.Equals($destinationRoot, [StringComparison]::OrdinalIgnoreCase)) {
        Move-Item -LiteralPath $Source -Destination $Destination
        $count = @(Get-ChildItem -LiteralPath $Destination -Recurse -File -Force).Count
        return @{ source_present = $true; files = $count; operation = "same_volume_directory_move" }
    }

    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $files = @(Get-ChildItem -LiteralPath $Source -Recurse -File -Force)
    foreach ($file in $files) {
        $relative = $file.FullName.Substring($Source.Length).TrimStart('\')
        $target = Join-Path $Destination $relative
        $targetParent = Split-Path -Parent $target
        New-Item -ItemType Directory -Force -Path $targetParent | Out-Null
        $sourceHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash
        if (Test-Path -LiteralPath $target -PathType Leaf) {
            $targetHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $target).Hash
            if ($sourceHash -ine $targetHash) {
                throw "Save-root collision with different bytes; both copies preserved: $relative"
            }
        } else {
            Copy-Item -LiteralPath $file.FullName -Destination $target
            $targetHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $target).Hash
            if ($sourceHash -ine $targetHash) {
                throw "Copied file checksum mismatch; source retained: $relative"
            }
        }
    }

    # Source removal occurs only after every destination file is present and
    # byte-identical. A mismatch above leaves the entire source directory intact.
    Remove-Item -LiteralPath $Source -Recurse -Force
    return @{ source_present = $true; files = $files.Count; operation = "merged_and_sha256_verified" }
}

$oldRun = Join-Path $LocalAppData "Hyperplane-Sweep\runs\snap_dimacs10\experiment008"
$saveRun = Join-Path $SaveRoot "runs\snap_dimacs10\experiment008"
$oldInputs = Join-Path $LocalAppData "Hyperplane-Sweep\inputs\snap_dimacs10"
$saveInputs = Join-Path $SaveRoot "inputs\snap_dimacs10"
$checkoutCache = Join-Path $RepositoryRoot "data\cache\snap_dimacs10"

# Remove only the checkout junction, never its target. The target is moved
# below after its bytes have been collision-checked.
if (Test-Path -LiteralPath $checkoutCache) {
    $cacheItem = Get-Item -LiteralPath $checkoutCache -Force
    if ($cacheItem.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        $target = [string]$cacheItem.Target
        $allowedTargets = @($oldInputs, $saveInputs) |
            ForEach-Object { [IO.Path]::GetFullPath($_).TrimEnd('\') }
        if ($target -and -not ($allowedTargets | Where-Object {
            $_.Equals([IO.Path]::GetFullPath($target).TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)
        })) {
            throw "Unexpected SNAP cache junction target; refusing to detach it: $target"
        }
        & cmd.exe /d /c ('rmdir "' + $checkoutCache + '"')
        if ($LASTEXITCODE -ne 0 -or (Test-Path -LiteralPath $checkoutCache)) {
            throw "Could not safely detach the checkout SNAP cache junction."
        }
    } else {
        Move-DirectorySafely $checkoutCache $saveInputs | Out-Null
    }
}

$inputMigration = Move-DirectorySafely $oldInputs $saveInputs
$runMigration = Move-DirectorySafely $oldRun $saveRun
New-Item -ItemType Directory -Force -Path $saveInputs | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $saveRun) | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $checkoutCache) | Out-Null

if (-not (Test-Path -LiteralPath $checkoutCache)) {
    New-Item -ItemType Junction -Path $checkoutCache -Target $saveInputs | Out-Null
}
$junction = Get-Item -LiteralPath $checkoutCache -Force
if (-not ($junction.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw "SNAP input cache is not a junction to the durable save root."
}

$ops = Join-Path $SaveRoot "ops\experiment008"
New-Item -ItemType Directory -Force -Path $ops | Out-Null
$receipt = @{
    schema_version = 1
    computer_name = $env:COMPUTERNAME
    runner_name = $env:RUNNER_NAME
    workflow_run_id = $env:GITHUB_RUN_ID
    migrated_at_utc = [DateTime]::UtcNow.ToString("o")
    localappdata_run_source = $oldRun
    durable_run_destination = $saveRun
    run_migration = $runMigration
    localappdata_input_source = $oldInputs
    durable_input_destination = $saveInputs
    input_migration = $inputMigration
    checkout_cache_junction = $checkoutCache
    save_root = $SaveRoot
    localappdata_used_for_experiment_data = $false
}
$receiptPath = Join-Path $ops "vm-save-migration.json"
$receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding UTF8

Write-Host "Durable VM save root: $SaveRoot"
Write-Host "Recovered experiment008 files: $($runMigration.files)"
Write-Host "Recovered SNAP input-cache files: $($inputMigration.files)"
Write-Host "Migration receipt: $receiptPath"
