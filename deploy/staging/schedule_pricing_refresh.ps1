param(
    [switch]$Register,
    [switch]$Unregister,
    [switch]$RunDryCheck,
    [switch]$RunFetchToStaging,
    [ValidateSet("DryCheck", "FetchToStaging")]
    [string]$Mode = "DryCheck",
    [string]$TaskName = "NexaQuery-PricingDryRunCheck",
    [string]$ScheduleTime = "03:30"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$RefreshScript = Join-Path $RepoRoot "scripts\refresh_ec2_pricing.py"
$LogDir = Join-Path $PSScriptRoot "logs"
$LogFile = Join-Path $LogDir "pricing_refresh_check.log"

if (-not (Test-Path $VenvPython) -or -not (Test-Path $RefreshScript)) {
    Write-Error "Required .venv Python or refresh_ec2_pricing.py not found."
    exit 1
}

if ($RunDryCheck -or $RunFetchToStaging) {
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
    $stamp = (Get-Date).ToUniversalTime().ToString("o")
    $op = if ($RunFetchToStaging) { "fetch_to_staging" } else { "dry_run_check" }
    Push-Location $RepoRoot
    try {
        if ($RunFetchToStaging) {
            # Explicit fetch-to-staging ONLY. NEVER passes --activate.
            $out = & $VenvPython $RefreshScript --fetch 2>&1
        } else {
            # Offline dry-run validation ONLY. No network calls.
            $out = & $VenvPython $RefreshScript 2>&1
        }
        $rc = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    Add-Content -Path $LogFile -Value "[$stamp] op=$op exit=$rc"
    Add-Content -Path $LogFile -Value ($out -join "`n")
    Write-Output ($out -join "`n")
    exit $rc
}

if ($Register) {
    # Disabled by default. Supports DryCheck or FetchToStaging; NEVER supplies --activate.
    $flag = if ($Mode -eq "FetchToStaging") { "-RunFetchToStaging" } else { "-RunDryCheck" }
    $action = New-ScheduledTaskAction `
        -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" $flag" `
        -WorkingDirectory $RepoRoot
    $trigger = New-ScheduledTaskTrigger -Daily -At $ScheduleTime
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries
    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Description "NexaQuery disabled-by-default EC2 pricing staging job ($Mode; never activates)." `
        -Force | Out-Null
    Disable-ScheduledTask -TaskName $TaskName | Out-Null
    Write-Output "Registered disabled task '$TaskName' (mode=$Mode, daily at $ScheduleTime, never activates)."
    exit 0
}

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "Unregistered task '$TaskName' if present."
    exit 0
}

Write-Output "Usage: .\deploy\staging\schedule_pricing_refresh.ps1 [-RunDryCheck | -RunFetchToStaging | -Register [-Mode DryCheck|FetchToStaging] | -Unregister]"
