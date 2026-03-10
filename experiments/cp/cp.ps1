$ErrorActionPreference = "Stop"
$exp = "myexp"
$subexp = "mysubexp"

# delete only subexp dir under exp
$out_dir = Join-Path -Path "multirun" -ChildPath $exp
$subexp_dir = Join-Path -Path $out_dir -ChildPath $subexp

if (Test-Path -Path $subexp_dir) {
    Remove-Item -Path $subexp_dir -Recurse -Force
}

python run.py -m exp=$exp subexp=$subexp `
method=cp method.c_rank=1,2 method.w_rank=1

python run.py -m exp=$exp subexp=$subexp `
method=cp method.w_rank=2,3 method.c_rank=2
