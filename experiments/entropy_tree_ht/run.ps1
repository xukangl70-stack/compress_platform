$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RunFile = Join-Path $Root "experiments\run.py"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

$Overrides = @(
    "exp=entropy_tree_ht",
    "task=compress",
    "data=data",
    "method=entropy_tree_ht",
    "reconstructor=exact",

    # 数据
    "data.use_cache=false",


    # 纠缠熵引导张量树/HT 参数
    "method.tree_option=MMI",
    "method.eps_leaf=1e-2",
    "method.eps_int=1e-3",
    "method.return_reconstruction=true",
    "method.verbose=true"
)

Push-Location $Root
try {
    & $Python $RunFile -m @Overrides
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}