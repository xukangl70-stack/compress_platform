$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RunFile = Join-Path $Root "experiments\run.py"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

$Overrides = @(
    "exp=tucker_hosvd",
    "task=compress",
    "data=data",
    "method=tucker_hosvd",
    "method.ranks=[8,17,16,4,120]",
    "data.tensor_name=channel,weights",
    "data.use_cache=true",
    "reconstructor=exact"
)

Push-Location $Root
try {
    & $Python $RunFile -m @Overrides
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
