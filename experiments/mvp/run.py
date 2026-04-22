from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN_FILE = ROOT / "run.py"
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"


def build_overrides() -> list[str]:
    return [
        "exp=mvp",
        "task=compress",
        "data=simulink",
        "method=tensor_ring_svd",
        "method.mode_order=[0,2,3,1,4]",
        "method.tr_ranks=[1,8,64,224,256,1]",
        "reconstructor=simple_svd",
        "reconstructor.partition_key=tr_bond_0",
        "reconstructor.projector_rank=2",
        "reconstructor.svd_driver=gesdd",
        "data.tensor_name=channel,weights",
    ]


def main() -> int:
    python_executable = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
    command = [python_executable, str(RUN_FILE), "-m", *build_overrides(), *sys.argv[1:]]
    completed = subprocess.run(command, cwd=ROOT)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
