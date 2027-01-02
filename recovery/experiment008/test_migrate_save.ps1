$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "migrate_save.ps1"
$temp = Join-Path $env:TEMP ("hs-save-migration-test-" + [Guid]::NewGuid().ToString("N"))
$profile = Join-Path $temp "profile"
$local = Join-Path (Join-Path $profile "AppData") "Local"
$repo = Join-Path $temp "repo"
$save = Join-Path (Join-Path $profile "Hyperplane-Sweep") "save"
$oldRun = Join-Path (Join-Path (Join-Path $local "Hyperplane-Sweep") "runs") "snap_dimacs10\experiment008"
$oldInputs = Join-Path (Join-Path (Join-Path $local "Hyperplane-Sweep") "inputs") "snap_dimacs10"
$cache = Join-Path (Join-Path (Join-Path $repo "data") "cache") "snap_dimacs10"
$saveRun = Join-Path (Join-Path (Join-Path $save "runs") "snap_dimacs10") "experiment008"
$saveInputs = Join-Path (Join-Path $save "inputs") "snap_dimacs10"
$graphDir = Join-Path (Join-Path $oldRun "worker") "graphs"
$saveGraphDir = Join-Path (Join-Path $saveRun "worker") "graphs"

try {
    New-Item -ItemType Directory -Force -Path $graphDir,$oldInputs,(Split-Path -Parent $cache) | Out-Null
    Set-Content -LiteralPath (Join-Path $graphDir "state.json") -Value '{"state":"checkpoint"}' -NoNewline
    Set-Content -LiteralPath (Join-Path $oldInputs "download_manifest.json") -Value '{"graphs":{}}' -NoNewline
    New-Item -ItemType Junction -Path $cache -Target $oldInputs | Out-Null

    & $script -Label "02" -RepositoryRoot $repo -UserProfile $profile -LocalAppData $local -SaveRoot $save
    if (Test-Path -LiteralPath $oldRun) { throw "Old experiment run directory was not moved." }
    if (Test-Path -LiteralPath $oldInputs) { throw "Old input cache was not moved." }
    if (-not (Test-Path -LiteralPath (Join-Path $saveGraphDir "state.json"))) {
        throw "Experiment checkpoint was not recovered into the save directory."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $saveInputs "download_manifest.json"))) {
        throw "SNAP input manifest was not recovered into the save directory."
    }
    $link = Get-Item -LiteralPath $cache -Force
    if (-not ($link.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Checkout cache was not recreated as a junction."
    }

    # A pre-existing identical destination is merged safely.
    New-Item -ItemType Directory -Force -Path $graphDir | Out-Null
    Set-Content -LiteralPath (Join-Path $graphDir "state.json") -Value '{"state":"checkpoint"}' -NoNewline
    Set-Content -LiteralPath (Join-Path $graphDir "extra.json") -Value '{"extra":true}' -NoNewline
    & $script -Label "02" -RepositoryRoot $repo -UserProfile $profile -LocalAppData $local -SaveRoot $save
    if (Test-Path -LiteralPath $oldRun) { throw "Identical source was not removed after checksum confirmation." }
    if (-not (Test-Path -LiteralPath (Join-Path $saveGraphDir "extra.json"))) {
        throw "New file was not merged into the durable save directory."
    }

    # A conflicting destination must fail closed and preserve the source.
    New-Item -ItemType Directory -Force -Path $graphDir | Out-Null
    Set-Content -LiteralPath (Join-Path $graphDir "conflict.json") -Value "source" -NoNewline
    Set-Content -LiteralPath (Join-Path $saveGraphDir "conflict.json") -Value "destination" -NoNewline
    $failed = $false
    try {
        & $script -Label "02" -RepositoryRoot $repo -UserProfile $profile -LocalAppData $local -SaveRoot $save
    } catch {
        $failed = $true
    }
    if (-not $failed) { throw "Conflicting destination unexpectedly succeeded." }
    if (-not (Test-Path -LiteralPath (Join-Path $graphDir "conflict.json"))) {
        throw "Conflicting source was deleted; recovery must preserve it."
    }

    Write-Host "PASS: same-volume move, checksum-verified merge, junction recreation and conflict preservation."
}
finally {
    if (Test-Path -LiteralPath $cache) {
        & cmd.exe /d /c ('rmdir "' + $cache + '"') | Out-Null
    }
    if (Test-Path -LiteralPath $temp) {
        Remove-Item -LiteralPath $temp -Recurse -Force
    }
}
