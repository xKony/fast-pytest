# bench_common.ps1
# Shared telemetry runner + summary formatting for benchmark scripts.
# Dot-source this file from run_bench.ps1 / run_excel_bench.ps1.
#
# Metrics are collected by bench_telemetry.py (stdlib only):
#   Peak/Avg RAM = summed Working Set (RSS on Linux/macOS) across the root
#                  process and all live descendants, sampled every Interval
#                  seconds; per-process peaks also come from the OS counters.
#   CPU          = total user + kernel seconds across the process tree
#                  (Win32 Job Object on Windows, RUSAGE_CHILDREN on POSIX).
#   CPU Util %   = total CPU time / wall time * 100 (100% = one full core;
#                  can exceed 100% when multiple workers run in parallel).

$script:BenchTelemetryScript = Join-Path $PSScriptRoot "bench_telemetry.py"

function Format-BenchNumber {
    param(
        [AllowNull()]$Value,
        [string]$Format = "0.0"
    )
    if ($null -eq $Value) { return "-" }
    return ([double]$Value).ToString($Format, [System.Globalization.CultureInfo]::InvariantCulture)
}

function Invoke-BenchRun {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Label,
        [Parameter(Mandatory)][string]$WorkingDirectory,
        [Parameter(Mandatory)][string[]]$Argv,
        [string[]]$ThenArgv = @(),
        [string]$Python = "python",
        [double]$Interval = 0.05,
        [double]$TimeoutSeconds = 0,
        [switch]$ShowWorkers
    )

    $helperArgs = @(
        $script:BenchTelemetryScript,
        "--cwd", $WorkingDirectory,
        "--interval", $Interval.ToString([System.Globalization.CultureInfo]::InvariantCulture)
    )
    if ($TimeoutSeconds -gt 0) {
        $helperArgs += @("--timeout", $TimeoutSeconds.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    }
    $helperArgs += "--"
    $helperArgs += $Argv
    if ($ThenArgv.Count -gt 0) {
        $helperArgs += "--then"
        $helperArgs += $ThenArgv
    }

    $raw = & $Python @helperArgs | Out-String
    $helperExit = $LASTEXITCODE
    if ($helperExit -ne 0 -or [string]::IsNullOrWhiteSpace($raw)) {
        Write-Host "  [FAIL] $Label : telemetry helper failed (exit $helperExit)" -ForegroundColor Red
        return [PSCustomObject]@{
            Label            = $Label
            Seconds          = 0.0
            Speedup          = "-"
            PeakRamMB        = $null
            AvgRamMB         = $null
            PeakCommitMB     = $null
            CpuTotalSeconds  = $null
            CpuPercent       = $null
            CoresUsed        = $null
            Processes        = $null
            ExitCode         = if ($helperExit -ne 0) { $helperExit } else { -1 }
            TimedOut         = $false
            MemorySource     = $null
            CpuSource        = $null
            Workers          = @()
        }
    }

    try {
        $data = $raw | ConvertFrom-Json
    } catch {
        Write-Host "  [FAIL] $Label : could not parse telemetry output: $($_.Exception.Message)" -ForegroundColor Red
        return [PSCustomObject]@{
            Label            = $Label
            Seconds          = 0.0
            Speedup          = "-"
            PeakRamMB        = $null
            AvgRamMB         = $null
            PeakCommitMB     = $null
            CpuTotalSeconds  = $null
            CpuPercent       = $null
            CoresUsed        = $null
            Processes        = $null
            ExitCode         = -1
            TimedOut         = $false
            MemorySource     = $null
            CpuSource        = $null
            Workers          = @()
        }
    }

    $secs = [math]::Round([double]$data.wall_seconds, 3)
    $peak = $data.peak_working_set_mb
    $avg = $data.average_working_set_mb
    $cpu = $data.cpu_total_seconds
    $cpuPct = $data.avg_cpu_percent
    $procs = $data.max_concurrent_processes
    $code = [int]$data.exit_code
    $timedOut = [bool]$data.timed_out

    if ($timedOut) {
        Write-Host "  [FAIL] $Label : TIMEOUT (${secs}s, peak $(Format-BenchNumber $peak '0.0') MB)" -ForegroundColor Red
    } elseif ($code -ne 0) {
        Write-Host "  [FAIL] $Label (exit $code, ${secs}s, peak $(Format-BenchNumber $peak '0.0') MB)" -ForegroundColor Red
    } else {
        $msg = "  [OK]   $Label : $((Format-BenchNumber $secs '0.00'))s | peak RAM $(Format-BenchNumber $peak '0.0') MB (avg $(Format-BenchNumber $avg '0.0') MB) | CPU $(Format-BenchNumber $cpu '0.00')s ($(Format-BenchNumber $cpuPct '0.0')%)"
        Write-Host $msg -ForegroundColor Green
    }

    if ($code -ne 0 -and $data.output_tail) {
        Write-Host "    --- output tail ---" -ForegroundColor DarkYellow
        foreach ($line in ($data.output_tail -split "`r?`n")) {
            Write-Host "    $line" -ForegroundColor DarkYellow
        }
    }

    if ($ShowWorkers -and $data.workers -and $data.workers.Count -gt 0) {
        Write-Host "    Per-worker breakdown ($Label):" -ForegroundColor DarkGray
        $workerRows = $data.workers | ForEach-Object {
            [PSCustomObject]@{
                PID       = $_.pid
                Role      = $_.role
                Process   = $_.name
                'Peak WS (MB)' = Format-BenchNumber $_.peak_working_set_mb '0.0'
                'CPU (s)' = Format-BenchNumber $_.cpu_total_seconds '0.00'
            }
        }
        $workerRows | Format-Table -AutoSize | Out-String | Write-Host
    }

    return [PSCustomObject]@{
        Label            = $Label
        Seconds          = $secs
        Speedup          = "-"
        PeakRamMB        = $peak
        AvgRamMB         = $avg
        PeakCommitMB     = $data.peak_commit_mb
        CpuTotalSeconds  = $cpu
        CpuUserSeconds   = $data.cpu_user_seconds
        CpuSystemSeconds = $data.cpu_system_seconds
        CpuPercent       = $cpuPct
        CpuMachinePercent = $data.avg_cpu_machine_percent
        CoresUsed        = $data.cores_used
        Processes        = $procs
        TotalProcesses   = $data.total_processes
        UniqueProcesses  = $data.unique_processes
        ExitCode         = $code
        TimedOut         = $timedOut
        MemorySource     = $data.memory_source
        CpuSource        = $data.cpu_source
        LogicalCpus      = $data.logical_cpus
        Workers          = $data.workers
    }
}

function Write-BenchSummary {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][object[]]$Results
    )

    if (-not $Results -or $Results.Count -eq 0) {
        Write-Host "No benchmark results." -ForegroundColor Yellow
        return
    }

    $baseline = [double]($Results | Select-Object -First 1).Seconds
    $rows = foreach ($r in $Results) {
        $speedup = if ($r.Seconds -gt 0 -and $baseline -gt 0) {
            "$((Format-BenchNumber ($baseline / $r.Seconds) '0.00'))x"
        } else { "-" }
        [PSCustomObject]@{
            Runner         = $r.Label
            Seconds        = Format-BenchNumber $r.Seconds '0.00'
            Speedup        = $speedup
            'Peak RAM (MB)' = Format-BenchNumber $r.PeakRamMB '0.0'
            'Avg RAM (MB)' = Format-BenchNumber $r.AvgRamMB '0.0'
            'CPU (s)'      = Format-BenchNumber $r.CpuTotalSeconds '0.00'
            'CPU Util (%)' = Format-BenchNumber $r.CpuPercent '0.0'
            Procs          = if ($null -ne $r.Processes) { $r.Processes } else { "-" }
            Exit           = $r.ExitCode
        }
    }

    Write-Host ""
    Write-Host "==> Summary:" -ForegroundColor Cyan
    $rows | Format-Table -AutoSize
    Write-Host "  RAM = peak/average summed Working Set (Windows) or RSS (Linux/macOS) across parent + all descendants." -ForegroundColor DarkGray
    Write-Host "  CPU Util (%) = total user+kernel CPU time / wall time x 100 (100% = one full core; can exceed 100% with parallel workers)." -ForegroundColor DarkGray

    Write-Host ""
    Write-Host "==> README-ready Markdown:" -ForegroundColor Cyan
    Write-Host "| Runner | Wall Time | Speedup | Peak RAM | Avg RAM | CPU Time | Avg CPU Util | Processes |"
    Write-Host "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    foreach ($r in $Results) {
        $secs = Format-BenchNumber $r.Seconds '0.00'
        $speedup = if ($r.Seconds -gt 0 -and $baseline -gt 0) {
            "$((Format-BenchNumber ($baseline / $r.Seconds) '0.00'))x"
        } else { "-" }
        $peak = Format-BenchNumber $r.PeakRamMB '0.0'
        $avg = Format-BenchNumber $r.AvgRamMB '0.0'
        $cpu = Format-BenchNumber $r.CpuTotalSeconds '0.00'
        $cpuPct = Format-BenchNumber $r.CpuPercent '0.0'
        $procs = if ($null -ne $r.Processes) { $r.Processes } else { "-" }
        $suffix = if ($r.ExitCode -ne 0) { " (exit $($r.ExitCode))" } else { "" }
        Write-Host "| $($r.Label)$suffix | ${secs}s | $speedup | ${peak} MB | ${avg} MB | ${cpu}s | ${cpuPct}% | $procs |"
    }
}
