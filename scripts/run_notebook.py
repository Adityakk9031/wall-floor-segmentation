"""Executes the notebook top to bottom in an empty directory, as a fresh runtime would.
python scripts/run_notebook.py <empty dir> [--train]"""
import os, sys, time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

nb_path = Path(__file__).resolve().parents[1] / "notebooks/wall_floor_segmentation.ipynb"
run, t = Path(sys.argv[1]).resolve(), time.time()
nb = nbformat.read(nb_path, 4)
if "--train" in sys.argv:            # only proves that the training cells run; not a real training
    os.environ["TRAIN_ARGS"] = "--max-steps 10 --batch 4"
    for c in nb.cells:
        c.source = c.source.replace("RUN_TRAINING = False", "RUN_TRAINING = True")
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(run)}}).execute()
for c in nb.cells:
    for o in c.get("outputs", []):
        if o.output_type == "stream":
            print(o.text.strip()[-300:])
out = run / "executed.ipynb"
nbformat.write(nb, out)
print(f"OK in {time.time() - t:.0f}s ->", out, f"{out.stat().st_size / 2**20:.1f} MB")
