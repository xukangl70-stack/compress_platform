$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RunFile = Join-Path $Root "experiments\run.py"
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$Python = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

#   本脚本分两段 Hydra multirun：
#     1. @CommonOverrides + @TrOverrides
#     2. @CommonOverrides + @FctnOverrides
#
#   method.sketch_method：ALS 更新方式。
#       exact：完整最小二乘 ALS，不做草图，MAC 和内存都更重。
#       ksrft：KSRFT 草图 ALS，需显式设置 sketch_size。
#     其它可选: leverage、tensorsketch
#
#   method.sketch_size：
#     草图行数。必须显式指定整数或每个 mode 一个值的列表。
#     支持每个 mode 不同的 sketch_size，例如：method.sketch_size=[512,1024,512,1024,512]
#     对 TR，mode k 的未知数列数为 ranks[k-1] * ranks[k]；sketch_size 小于列数时会直接报错，需 sketch_size 或降低 rank。
#
#   method.init：
#     core 初始化方式。random 表示随机初始化。
#     backend 同时支持 rrf 或直接传入 core 列表;
#     可以考虑 rrf，但需要额外配置 rrf_options。
#      RRF init:
#       "method.init=rrf",
#       "method.rrf_options.basis_ranks=null",
#       "method.rrf_options.oversamp=5",
#       "method.rrf_options.epsilon=0.3",
#       "method.rrf_options.countsketch=false",
#       "method.rrf_options.basis_sketch_size=null",
#       "method.rrf_options.basis_countsketch_size=null",
#       "method.rrf_options.small_maxiters=0",
#
#   method.maxiters：
#     ALS sweep 次数。一次 sweep 会依次更新所有 mode 的 core。
#
# TR 参数（TrOverrides）：
#   method.ranks：
#     TR ALS 的 ring bond rank，长度必须等于张量阶数 ndim。
#     core k 的形状为：
#       (ranks[k-1], mode_dim[k], ranks[k])
#     若使用高 rank例如[4,64,224,224,2]，最大列数为 224*224=50176，sketch_size=512 对 KSRFT 不合理。
#     本脚本默认改用轻量 rank [4,8,16,16,2]，便于 512 行草图正常运行。
#
# FCTN 参数（FctnOverrides）：
#   method.ranks：
#     FCTN rank 可写成三种形式：
#       1. 标量：所有边使用同一个 rank，例如 2。
#       2. 上三角向量：长度为 ndim*(ndim-1)/2。5 维张量需要 10 个值，
#          顺序为 (0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)。
#       3. ndim x ndim rank matrix。

$CommonOverrides = @(
    "exp=tensor_sketch_als",
    "task=compress",
    "data=data",
    "method=tensor_sketch_als",
    "method.mode_order=[0,2,3,1,4]",
    "method.sketch_method=exact,ksrft",
    "method.sketch_size=2048",
    "method.init=random",
    "method.maxiters=1",
    "method.tol=0",
    "method.random_state=2026",
    "data.tensor_name=channel",
    "data.use_cache=true",
    "reconstructor=exact"
)

$TrOverrides = @(
    "method.framework=tr",
    "method.ranks=[4,8,16,16,2]"
)

$FctnOverrides = @(
    "method.framework=fctn",
    "method.ranks=5"
)

Push-Location $Root
try {
    & $Python $RunFile -m @CommonOverrides @TrOverrides
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Python $RunFile -m @CommonOverrides @FctnOverrides
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
