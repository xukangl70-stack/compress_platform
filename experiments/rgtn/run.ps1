$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RunFile = Join-Path $Root "experiments\run.py"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

$Overrides = @(
    "exp=rgtn",
    "task=compress",
    "data=data",
    "method=rgtn",
    "reconstructor=exact",
    "data.use_cache=false",
    # RGTN parameters
    "method.device=cuda",
    "method.num_nodes=5",
    "method.initial_rank=3",
    "method.scales=1",
    "method.exp_steps=25",
    "method.comp_steps=5",
    "method.epochs=200",
    "method.timeout_per_proposal=0",
    "method.lambda_re=120.0",
    "method.re_target=0.036",
    "method.cr_target=0.2",

    # Data tensors
    "data.tensor_name=channel"
)

Push-Location $Root
try {
    & $Python $RunFile -m @Overrides
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}