# run_excel_bench.ps1
# Benchmarks sequential pytest vs pytest-xdist vs fast-pytest on a 1,000-test
# business/enterprise Excel suite (polars + fastexcel + xlsxwriter + pandas + openpyxl),
# capturing wall time, process-tree peak/average RAM, and CPU usage.
#
# Memory/CPU telemetry is collected by bench/bench_telemetry.py (Python stdlib
# only) via bench/bench_common.ps1. See bench/README.md for OS-specific notes.

[CmdletBinding()]
param(
    [int]$Jobs = 4,
    [int]$HighJobs = 8,
    [string]$PythonVersion = "3.13",
    [double]$SampleInterval = 0.05,
    [double]$TimeoutSeconds = 0,
    [switch]$PerWorker,
    [switch]$SkipSetup,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "bench_common.ps1")

$repoRoot = Split-Path -Parent $PSScriptRoot
$suiteDir = Join-Path $PSScriptRoot ".excel-suite"
$venvDir  = Join-Path $suiteDir ".venv"
$venvPy   = Join-Path $venvDir "Scripts\python.exe"
$binary   = Join-Path $repoRoot "target\release\fast-pytest.exe"

if (-not $SkipBuild -or -not (Test-Path $binary)) {
    Write-Host "==> Building fast-pytest (release)..." -ForegroundColor Cyan
    & cargo build --release --manifest-path (Join-Path $repoRoot "Cargo.toml")
    if ($LASTEXITCODE -ne 0) { Write-Error "cargo build --release failed" }
}

if (-not $SkipSetup -or -not (Test-Path $venvPy)) {
    Write-Host "==> Ensuring Python $PythonVersion benchmark venv (polars, pandas, openpyxl, fastexcel, xlsxwriter, pytest-xdist)..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $suiteDir | Out-Null
    if (-not (Test-Path $venvPy)) {
        & uv venv --python $PythonVersion $venvDir
        if ($LASTEXITCODE -ne 0) { Write-Error "uv venv failed" }
    }
    & uv pip install --python $venvPy pytest pytest-xdist polars fastexcel xlsxwriter pandas openpyxl
    if ($LASTEXITCODE -ne 0) { Write-Error "uv pip install failed" }
}

Write-Host "==> Generating 1,000-test Excel business suite..." -ForegroundColor Cyan
& $venvPy (Join-Path $PSScriptRoot "generate_excel_suite.py") $suiteDir
if ($LASTEXITCODE -ne 0) { Write-Error "generate_excel_suite.py failed" }

$results = @()

Push-Location $suiteDir
try {
    Write-Host ""
    Write-Host "==> Planned shard layout (fast-pytest -j $Jobs --dry-run):" -ForegroundColor Cyan
    & $binary -j $Jobs --dry-run

    Write-Host ""
    Write-Host "==> Running benchmarks (Jobs = $Jobs, HighJobs = $HighJobs, sample interval = ${SampleInterval}s)..." -ForegroundColor Cyan

    $runParams = @{
        WorkingDirectory = $suiteDir
        Python           = "python"
        Interval         = $SampleInterval
        TimeoutSeconds   = $TimeoutSeconds
        ShowWorkers      = [bool]$PerWorker
    }

    # 1. Sequential pytest (all 1,000 tests)
    $results += Invoke-BenchRun @runParams -Label "pytest (sequential, 1000 tests)" -Argv @($venvPy, "-m", "pytest", "-q")

    # 2. pytest-xdist -n $Jobs (parallel non-serial + sequential serial so shared .xlsx doesn't race)
    $results += Invoke-BenchRun @runParams -Label "pytest-xdist -n $Jobs (+ serial)" `
        -Argv @($venvPy, "-m", "pytest", "-n", "$Jobs", "-m", "not serial", "-q") `
        -ThenArgv @($venvPy, "-m", "pytest", "-m", "serial", "-q")

    # 3. fast-pytest -j $Jobs (cold, no cache)
    $cachePath = Join-Path $suiteDir ".fast-pytest-cache.json"
    if (Test-Path $cachePath) { Remove-Item $cachePath -Force }
    $results += Invoke-BenchRun @runParams -Label "fast-pytest -j $Jobs (cold)" -Argv @($binary, "-j", "$Jobs", "--", "-q")

    # 4. fast-pytest -j $Jobs (warm cache, LPT duration balancing)
    $results += Invoke-BenchRun @runParams -Label "fast-pytest -j $Jobs (warm cache)" -Argv @($binary, "-j", "$Jobs", "--", "-q")

    if ($HighJobs -gt $Jobs) {
        # 5. pytest-xdist -n $HighJobs
        $results += Invoke-BenchRun @runParams -Label "pytest-xdist -n $HighJobs (+ serial)" `
            -Argv @($venvPy, "-m", "pytest", "-n", "$HighJobs", "-m", "not serial", "-q") `
            -ThenArgv @($venvPy, "-m", "pytest", "-m", "serial", "-q")

        # 6. fast-pytest -j $HighJobs (warm cache)
        $results += Invoke-BenchRun @runParams -Label "fast-pytest -j $HighJobs (warm cache)" -Argv @($binary, "-j", "$HighJobs", "--", "-q")
    }

    # 7. fast-pytest --changed (edit bizapp/rules.py -> only unit tests run, zero pandas/polars import!)
    Add-Content -Path (Join-Path $suiteDir "bizapp\rules.py") -Value "`n# touch for --changed benchmark"
    $results += Invoke-BenchRun @runParams -Label "fast-pytest --changed (bizapp/rules.py)" -Argv @($binary, "-j", "$Jobs", "--changed", "--", "-q")
    & git checkout -- bizapp/rules.py | Out-Null

    # 8. fast-pytest --changed (edit bizapp/polars_pipeline.py -> only polars + serial tests run!)
    Add-Content -Path (Join-Path $suiteDir "bizapp\polars_pipeline.py") -Value "`n# touch for --changed benchmark"
    $results += Invoke-BenchRun @runParams -Label "fast-pytest --changed (bizapp/polars_pipeline.py)" -Argv @($binary, "-j", "$Jobs", "--changed", "--", "-q")
    & git checkout -- bizapp/polars_pipeline.py | Out-Null
}
finally {
    Pop-Location
}

Write-BenchSummary -Results $results
