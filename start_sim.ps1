param(
    [string]$Preset = "bench_l1_arm_pick",
    [int]$Port = 8765,
    [string]$BindHost = "127.0.0.1",
    [Nullable[double]]$Pitch = $null,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    $exe = $venvPy
    $baseArgs = @()
} else {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    $exe = if ($pyCmd) { $pyCmd.Source } else { "py" }
    $baseArgs = if ($pyCmd) { @() } else { @("-3") }
}

$srvArgs = $baseArgs + @("sim_server.py", "--host", $BindHost, "--port", "$Port", "--preset", $Preset)
if ($null -ne $Pitch) {
    $srvArgs += @("--pitch", "$Pitch")
}
if ($NoBrowser) {
    $srvArgs += "--no-browser"
}

& $exe @srvArgs
exit $LASTEXITCODE
