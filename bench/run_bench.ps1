# run_bench.ps1
# Benchmarks sequential pytest vs pytest-xdist (if installed) vs fast-pytest

[CmdletBinding()]
param(
    [int]$Jobs = 4
)

$ErrorActionPreference = "Stop"

$repoRoot  = Split-Path -Parent $PSScriptRoot
$suiteDir  = Join-Path $PSScriptRoot ".generated-suite"
$binary    = Join-Path $repoRoot "target\release\fast-pytest.exe"

Write-Host "==> Building fast-pytest (release)..." -ForegroundColor Cyan
& cargo build --release --manifest-path (Join-Path $repoRoot "Cargo.toml")
if ($LASTEXITCODE -ne 0) { Write-Error "cargo build --release failed" }

Write-Host "==> Generating synthetic test suite..." -ForegroundColor Cyan
& python (Join-Path $PSScriptRoot "generate_suite.py") $suiteDir
if ($LASTEXITCODE -ne 0) { Write-Error "generate_suite.py failed" }

function Measure-Run {
    param([string]$Label, [scriptblock]$Action)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Action | Out-Null
    $code = $LASTEXITCODE
    $sw.Stop()
    if ($code -ne 0) {
        Write-Host "  [FAIL] $Label (exit $code, $([math]::Round($sw.Elapsed.TotalSeconds, 2))s)" -ForegroundColor Red
    } else {
        Write-Host "  [OK]   $Label : $([math]::Round($sw.Elapsed.TotalSeconds, 2))s" -ForegroundColor Green
    }
    return [PSCustomObject]@{ Label = $Label; Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 2); ExitCode = $code }
}

$results = @()

Push-Location $suiteDir
try {
    Write-Host ""
    Write-Host "==> Running benchmarks (Jobs = $Jobs)..." -ForegroundColor Cyan

    # 1. Sequential pytest
    $results += Measure-Run "pytest (sequential)" {
        & python -m pytest -q
    }

    # 2. pytest-xdist (only if installed)
    $xdistCheck = & python -c "import importlib.util; print(1 if importlib.util.find_spec('xdist') else 0)"
    $hasXdist = ($xdistCheck.Trim() -eq "1")
    if ($hasXdist) {
        $results += Measure-Run "pytest -n $Jobs (xdist)" {
            & python -m pytest -n $Jobs -q
        }
    } else {
        Write-Host "  [SKIP] pytest-xdist not installed in current python" -ForegroundColor DarkGray
    }

    # 3. fast-pytest cold (no cache)
    $cachePath = Join-Path $suiteDir ".fast-pytest-cache.json"
    if (Test-Path $cachePath) { Remove-Item $cachePath -Force }
    $results += Measure-Run "fast-pytest -j $Jobs (cold)" {
        & $binary -j $Jobs --pytest "python -m pytest" -- -q
    }

    # 4. fast-pytest warm (using cached timings)
    $results += Measure-Run "fast-pytest -j $Jobs (warm cache)" {
        & $binary -j $Jobs --pytest "python -m pytest" -- -q
    }

    # 5. fast-pytest --changed (edit app/billing.py -> only 2 affected test files run)
    Add-Content -Path (Join-Path $suiteDir "app\billing.py") -Value "`n# touch for --changed benchmark"
    $results += Measure-Run "fast-pytest --changed (1 module edited)" {
        & $binary -j $Jobs --changed --pytest "python -m pytest" -- -q
    }
    & git checkout -- app/billing.py | Out-Null
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "==> Summary:" -ForegroundColor Cyan
$results | Format-Table -AutoSize
