param(
    [string]$PathsJson = "",
    [string]$Agent = "A"
)

$ErrorActionPreference = "Stop"

$PythonExe = "C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe"
$OutputFile = Join-Path $PSScriptRoot "output\agent_A_3s_from_e_drive.npz"

if ([string]::IsNullOrWhiteSpace($PathsJson)) {
    $sample = Get-ChildItem -LiteralPath (Join-Path $env:USERPROFILE "Documents") `
        -Recurse -Filter "paths.json" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like "*path_plan_work*multi_output_test*" } |
        Select-Object -First 1
    if ($null -ne $sample) {
        $PathsJson = $sample.FullName
    }
}

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "MotionBricks Windows Python was not found: $PythonExe"
}
if ([string]::IsNullOrWhiteSpace($PathsJson) -or -not (Test-Path -LiteralPath $PathsJson)) {
    throw "Example paths.json was not found: $PathsJson"
}

Set-Location -LiteralPath $PSScriptRoot
& $PythonExe .\run_motionbricks_path_inference.py `
    --paths $PathsJson `
    --agent $Agent `
    --max-seconds 3 `
    --output $OutputFile

if ($LASTEXITCODE -ne 0) {
    throw "MotionBricks inference failed with exit code $LASTEXITCODE"
}

& $PythonExe .\inspect_motionbricks_output.py $OutputFile
if ($LASTEXITCODE -ne 0) {
    throw "Output validation failed with exit code $LASTEXITCODE"
}

Write-Host "Short test completed: $OutputFile"
