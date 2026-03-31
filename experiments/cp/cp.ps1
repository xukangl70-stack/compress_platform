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
data.tensor_name=channel method=cp method.rank=1,2

python run.py -m exp=$exp subexp=$subexp `
data.tensor_name=weights method=cp method.rank=2,3
