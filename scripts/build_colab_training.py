"""Builds notebooks/train_on_colab.ipynb: finishes the training from round 3 on a free Colab GPU."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Finish the training on Colab

This continues the wall and floor training from round 3 of 5, retrains the U-Net, and runs all final tests. Nothing runs on your own computer except this browser tab.

1. **Runtime → Change runtime type → T4 GPU → Save**
2. **Runtime → Run all**. If Colab warns that the notebook comes from GitHub, choose *Run anyway*.
3. Keep this tab open. If the browser asks to allow several downloads, allow them.
4. At the end, `wall_floor_results.zip` is downloaded. That file is all that is needed.

**If Colab disconnects:** open the notebook again, drag the newest `wall_floor_progress.zip` from your Downloads into the *Files* panel on the left, and choose *Run all*. Training continues from that point.

**Optional:** tick `USE_GOOGLE_DRIVE` to save progress to your Drive instead. This survives a disconnect without any dragging, but Google will ask you to give this notebook access to your Drive.
""")
code('''
#@title 1. Settings and GPU check
USE_GOOGLE_DRIVE = False  #@param {type:"boolean"}
import os, sys, glob, shutil, subprocess, zipfile, time, torch
from pathlib import Path
COLAB = "google.colab" in sys.modules
if not torch.cuda.is_available() and not os.environ.get("WF_TEST"):
    raise RuntimeError("No GPU. Choose Runtime > Change runtime type > T4 GPU, then Run all again.")
print("GPU:", torch.cuda.get_device_name() if torch.cuda.is_available() else "none (test mode)")
DRIVE = None
if USE_GOOGLE_DRIVE and COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = Path("/content/drive/MyDrive/wall_floor_progress"); DRIVE.mkdir(exist_ok=True)''')
code('''
#@title 2. Get the code and any saved progress
BASE = Path.cwd() if Path.cwd().name != "wall-floor-segmentation" else Path.cwd().parent
REPO = BASE / "wall-floor-segmentation"
if not REPO.exists():
    subprocess.check_call(["git", "clone", "-q", "--depth", "1", "--branch", "retrain",
                           "https://github.com/Adityakk9031/wall-floor-segmentation.git", str(REPO)])
MODELS = "dino_sharp,dino_detail,dino_linear,dino_fast"
MAIN_STATE, UNET_STATE = (REPO / f"weights/resume_{t}.pt" for t in (MODELS.replace(",", "+"), "unet"))
SAVED = [str(p.relative_to(REPO)) for p in (MAIN_STATE, UNET_STATE)] + [
    f"weights/{n}.pt" for n in MODELS.split(",") + ["unet"]]

zips = sorted(glob.glob(str(BASE / "wall_floor_progress*.zip")), key=os.path.getmtime)
if DRIVE and any(DRIVE.iterdir()):
    for f in DRIVE.iterdir():
        shutil.copy(f, REPO / "weights" / f.name)
    print("restored progress from Google Drive")
elif zips and not MAIN_STATE.exists():
    zipfile.ZipFile(zips[-1]).extractall(REPO)
    print("restored progress from", zips[-1])
if not MAIN_STATE.exists():
    shutil.copy(REPO / "weights/start_round3.pt", MAIN_STATE)
    print("starting from round 3")''')
code('''
#@title 3. Download the dataset (967 MB) and the DINOv2 backbone (88 MB)
if not (REPO / "data/ADEChallengeData2016/sceneCategories.txt").exists():
    subprocess.check_call([sys.executable, "scripts/download.py"], cwd=REPO)
dino = REPO / "weights/external/dinov2_vits14_reg4_pretrain.pth"; dino.parent.mkdir(exist_ok=True)
if not dino.exists():
    torch.hub.download_url_to_file(
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth", str(dino))
assert dino.stat().st_size == 88291785, "incomplete download: delete the file and run this cell again"
print("data ready")''')
code('''
#@title 4. Helpers: run a step, save progress
def save_progress(download):
    """After every round: copy to Drive if enabled, otherwise download a zip at the chosen rounds."""
    have = [f for f in SAVED if (REPO / f).exists()]
    if DRIVE:
        for f in have:
            shutil.copy(REPO / f, DRIVE / Path(f).name)
    elif download:
        out = BASE / "wall_floor_progress.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in have:
                z.write(REPO / f, f)
        if COLAB:
            from google.colab import files
            files.download(str(out))

def run(*args, last_of_round=None, download_every=1, env=None):
    """Streams the output of one script and stops the notebook if it fails."""
    p = subprocess.Popen([sys.executable, "-u", *args], cwd=REPO, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    pending = None
    for line in p.stdout:
        if "warn" not in line.lower():
            print(line, end="")
        if pending:                                     # one line later, so the files are fully written
            save_progress(pending % download_every == 0); pending = None
        if last_of_round and line.startswith("epoch") and f" {last_of_round}:" in line:
            pending = int(line.split()[1])
    if p.wait():
        raise RuntimeError(f"{args[0]} failed: see the message above")
    if pending:
        save_progress(True)
TEST = os.environ.get("WF_TEST", "").split()           # only used to test this notebook''')
code('''
#@title 5. Finish the main model (rounds 4 and 5)
run("scripts/train.py", "--model", MODELS, "--size", "448", "--epochs", "5", "--batch", "16", "--workers", "2",
    "--resume", *TEST, last_of_round=MODELS.split(",")[-1])''')
code('''
#@title 6. Retrain the U-Net from scratch (25 rounds)
run("scripts/train.py", "--model", "unet", "--size", "320", "--epochs", "25", "--batch", "32", "--lr", "2e-3",
    "--workers", "2", "--resume", *TEST, last_of_round="unet", download_every=5)''')
code('''
#@title 7. Choose the decoder on dev photos, then run every test
best = torch.load(MAIN_STATE, map_location="cpu", weights_only=True)["best"]
MAIN = max(("dino_sharp", "dino_detail"), key=best.get)
print("dev scores:", {k: round(v, 4) for k, v in best.items()}, "-> main decoder:", MAIN)
env = {"MAIN": MAIN, "PY": sys.executable}
run("scripts/ablate.py", *(["lin_448"] if TEST else []), env=env)
subprocess.run(["bash", "scripts/test_all.sh"], cwd=REPO, env={**os.environ, **env}, check=True)
run("scripts/robustness.py", MAIN)
if not TEST:
    run("scripts/benchmark_all.py", "cuda", "cpu", env=env)''')
code('''
#@title 8. Download the results
import json
print(f"{'method':16s} wall   floor  mean")
for f in sorted((REPO / "results").glob("eval_test_*.json")):
    s = json.loads(f.read_text())["summary"]
    print(f"{s['name']:16s} {s['iou_wall']:.3f}  {s['iou_floor']:.3f}  {s['miou_wf']:.3f}")
(REPO / "results/main.json").write_text(json.dumps({"main": MAIN, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "test"}))
out = BASE / "wall_floor_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in [*(REPO / "results").glob("*.json"), *(REPO / "weights").glob("*.pt")]:
        if not f.name.startswith(("resume_", "start_")):
            z.write(f, f.relative_to(REPO))
print("finished:", out, f"{out.stat().st_size / 2**20:.0f} MB")
if COLAB:
    from google.colab import files
    files.download(str(out))''')

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
nbf.validate(nb); nbf.write(nb, ROOT / "notebooks/train_on_colab.ipynb"); print("built", len(cells), "cells")
