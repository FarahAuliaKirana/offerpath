# Registers a daily Windows Task Scheduler job that runs `offerpath daily`.
# Usage (from the project folder):  powershell -ExecutionPolicy Bypass -File scripts\schedule-windows.ps1 -Time 07:30
# Remove it again with:              Unregister-ScheduledTask -TaskName Offerpath-Daily -Confirm:$false
param(
    [string]$Time = "07:30",
    [string]$Python = ""   # defaults to the project's .venv
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = Join-Path $root ".venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) { throw "Python not found at $Python. Run 'uv sync' or pass -Python <path>." }

$log = Join-Path $root "data\daily.log"
$cmd = "cd /d `"$root`" && `"$Python`" -m offerpath.cli daily >> `"$log`" 2>&1"
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c $cmd"
$trigger = New-ScheduledTaskTrigger -Daily -At $Time
# Run when the laptop wakes up if it was asleep at the scheduled time.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "Offerpath-Daily" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Offerpath: fetch job openings and send the Telegram digest" -Force | Out-Null
Write-Host "Scheduled Offerpath-Daily at $Time every day. Log: $log"
