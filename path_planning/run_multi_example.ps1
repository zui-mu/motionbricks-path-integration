param(
    [string]$Python = "python",
    [string]$Output = ".\multi_output"
)

$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $MyInvocation.MyCommand.Path

& $Python (Join-Path $Project "plan_multi.py") `
    --scenario (Join-Path $Project "scenario_multi_example.json") `
    --output $Output
if ($LASTEXITCODE -ne 0) {
    throw "Multi-agent planning failed with exit code $LASTEXITCODE. See paths.json when it was generated."
}

& $Python (Join-Path $Project "visualize_multi.py") `
    --path (Join-Path $Output "paths.json") `
    --output $Output
if ($LASTEXITCODE -ne 0) {
    throw "Multi-agent visualization failed with exit code $LASTEXITCODE."
}
