$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RunFile = Join-Path $Root "experiments\run.py"

$CommonOverrides = @(
    "exp=tensor_train_svd",
    "data=data",
    "method=tensor_train_svd",
    "data.use_cache=true",
    "reconstructor=sketch_edge",
    "reconstructor.basis=leverage_sketch",
    "reconstructor.energy_keep=0.9992"
)

$ChannelOverrides = @(
    "data.tensor_name=channel",
    "method.mode_order=[1,0,5,4,2,3]",
    "method.tt_ranks=[1,8,48,160,160,160,1]"
)

$WeightsOverrides = @(
    "data.tensor_name=weights",
    "method.mode_order=[1,0,4,2,3]",
    "method.tt_ranks=[1,8,64,224,256,1]"
)

Push-Location $Root
& python $RunFile @($CommonOverrides + $ChannelOverrides)
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& python $RunFile @($CommonOverrides + $WeightsOverrides)
