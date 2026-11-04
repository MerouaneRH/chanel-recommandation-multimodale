"""Write a notebook from (kind, source) cells and execute it in place."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

KERNEL = {"name": "chanel-idm", "display_name": "Python (chanel-idm)", "language": "python"}

SETUP = """import os, sys
from pathlib import Path
if Path.cwd().name == "notebooks":
    os.chdir(Path.cwd().parent)
sys.path.insert(0, str(Path.cwd()))"""


def write_and_execute(cells: list[tuple[str, str]], out: Path, timeout: int = 1800) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                for kind, src in cells]
    nb.metadata["kernelspec"] = KERNEL
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", f"--ExecutePreprocessor.timeout={timeout}",
                    f"--ExecutePreprocessor.kernel_name={KERNEL['name']}", str(out)], check=True)
    print(f"executed -> {out}")
