"""Run every notebook top to bottom and save the outputs (charts, tables) inside the files,
so they can be read on GitHub without running anything.

Run from the project folder (about 15 minutes, notebook 05 trains 16 models):
    .venv\\Scripts\\python.exe -m src.run_notebooks            # all notebooks
    .venv\\Scripts\\python.exe -m src.run_notebooks 02_eda     # only names containing "02_eda"
"""
import sys
import time

import nbformat
from nbclient import NotebookClient

from src.config import ROOT

NOTEBOOK_DIR = ROOT / "notebooks"

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for path in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
        if wanted and not any(w in path.name for w in wanted):
            continue
        start = time.time()
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(NOTEBOOK_DIR)}}).execute()
        nbformat.write(nb, path)
        print(f"OK  {path.name}  ({(time.time() - start) / 60:.1f} min)", flush=True)
