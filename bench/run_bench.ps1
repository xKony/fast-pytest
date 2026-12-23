# run_bench.ps1
# Benchmarks sequential pytest vs pytest-xdist (if installed) vs fast-pytest,
# capturing wall time, process-tree peak/average RAM, and CPU usage.
#
# Memory/CPU telemetry is collected by bench/bench_telemetry.py (Python stdlib
# only) via bench/bench_common.ps1. See bench/README.md for OS-specific notes.

[CmdletBinding()]
param(
    [int]$Jobs = 4,
    [double]$SampleInterval = 0.05,
    [double]$TimeoutSeconds = 0,
    [switch]$PerWorker,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "bench_common.ps1")

$repoRoot  = Split-Path -Parent $PSScriptRoot
$suiteDir  = Join-Path $PSScriptRoot ".generated-suite"
$binary    = Join-Path $repoRoot "target\release\fast-pytest.exe"

if (-not $SkipBuild -or -not (Test-Path $binary)) {
    Write-Host "==> Building fast-pytest (release)..." -ForegroundColor Cyan
    & cargo build --release --manifest-path (Join-Path $repoRoot "Cargo.toml")
    if ($LASTEXITCODE -ne 0) { Write-Error "cargo build --release failed" }
}

Write-Host "==> Generating synthetic test suite..." -ForegroundColor Cyan
& python (Join-Path $PSScriptRoot "generate_suite.py") $suiteDir
if ($LASTEXITCODE -ne 0) { Write-Error "generate_suite.py failed" }

$results = @()

Push-Location $suiteDir
try {
    Write-Host ""
    Write-Host "==> Running benchmarks (Jobs = $Jobs, sample interval = ${SampleInterval}s)..." -ForegroundColor Cyan

    $runParams = @{
        WorkingDirectory = $suiteDir
        Python           = "python"
        Interval         = $SampleInterval
        TimeoutSeconds   = $TimeoutSeconds
        ShowWorkers      = [bool]$PerWorker
    }

    # 1. Sequential pytest
    $results += Invoke-BenchRun @runParams -Label "pytest (sequential)" -Argv @("python", "-m", "pytest", "-q")

    # 2. pytest-xdist (only if installed)
    $xdistCheck = & python -c "import importlib.util; print(1 if importlib.util.find_spec('xdist') else 0)"
    $hasXdist = ($xdistCheck.Trim() -eq "1")
    if ($hasXdist) {
        $results += Invoke-BenchRun @runParams -Label "pytest -n $Jobs (xdist)" -Argv @("python", "-m", "pytest", "-n", "$Jobs", "-q")
    } else {
        Write-Host "  [SKIP] pytest-xdist not installed in current python" -ForegroundColor DarkGray
    }

    # 3. fast-pytest cold (no cache)
    $cachePath = Join-Path $suiteDir ".fast-pytest-cache.json"
    if (Test-Path $cachePath) { Remove-Item $cachePath -Force }
    $results += Invoke-BenchRun @runParams -Label "fast-pytest -j $Jobs (cold)" -Argv @($binary, "-j", "$Jobs", "--pytest", "python -m pytest", "--", "-q")

    # 4. fast-pytest warm (using cached timings)
    $results += Invoke-BenchRun @runParams -Label "fast-pytest -j $Jobs (warm cache)" -Argv @($binary, "-j", "$Jobs", "--pytest", "python -m pytest", "--", "-q")

    # 5. fast-pytest --changed (edit app/billing.py -> only 2 affected test files run)
    Add-Content -Path (Join-Path $suiteDir "app\billing.py") -Value "`n# touch for --changed benchmark"
    $results += Invoke-BenchRun @runParams -Label "fast-pytest --changed (1 module edited)" -Argv @($binary, "-j", "$Jobs", "--changed", "--pytest", "python -m pytest", "--", "-q")
    & git checkout -- app/billing.py | Out-Null
}
finally {
    Pop-Location
}

Write-BenchSummary -Results $results
