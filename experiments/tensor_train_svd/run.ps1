$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RunFile = Join-Path $Root "experiments\run.py"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

$Overrides = @(
    "exp=tensor_train_svd",
    "task=compress",
    "data=data",
    "method=tensor_train_svd",
    "method.mode_order=[0,2,3,1,4]",
    "method.tt_ranks=[1,8,64,224,256,1]",
    "data.tensor_name=channel,weights",
    "data.use_cache=true",
    "reconstructor=sketch_edge",
    "reconstructor.basis=leverage_sketch",
    "reconstructor.energy_keep=0.9992"
)

Push-Location $Root
try {
    & $Python $RunFile -m @Overrides
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
