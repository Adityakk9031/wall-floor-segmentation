"""Builds notebooks/wall_floor_segmentation.ipynb. Prose lives in notebooks/text/*.md; tables come from
results/*.json, so numbers in the notebook cannot drift from the measurements."""
import base64, io, json, sys
from pathlib import Path

import nbformat as nbf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.tables import TABLES

MODULES = ["__init__", "data", "metrics", "models", "infer", "classical"]


def packed(ckpt):
    """fp16 copy of the parameters we trained, base64 encoded (~1.2 MB of text for 0.46M parameters)."""
    ck = torch.load(ROOT / ckpt, map_location="cpu", weights_only=True)
    ck["state"] = {k: v.half() if v.is_floating_point() else v for k, v in ck["state"].items()}
    b = io.BytesIO(); torch.save(ck, b)
    return base64.b64encode(b.getvalue()).decode()


def main():
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))

    def code(s, hide=False):
        c = nbf.v4.new_code_cell(s.strip())
        if hide:
            c.metadata.update({"cellView": "form", "jupyter": {"source_hidden": True}})
        cells.append(c)

    text = lambda n: (ROOT / f"notebooks/text/{n}.md").read_text()
    fill = lambda s: __import__("re").sub(r"\{\{(\w+)\}\}", lambda m: TABLES[m[1]](), s)

    md(fill(text("00_intro")))
    code('''
import sys, os, json, time, base64, io, urllib.request, pathlib
import importlib.util, subprocess
need = [p for m, p in {"cv2": "opencv-python-headless", "skimage": "scikit-image", "torch": "torch"}.items()
        if importlib.util.find_spec(m) is None]
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
import cv2, numpy as np, torch, matplotlib.pyplot as plt
WORK = pathlib.Path("wallfloor_work"); (WORK / "wallfloor").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK.resolve()))
print("torch", torch.__version__, "| device:", "cuda" if torch.cuda.is_available() else "cpu")''')
    md(fill(text("01_method")))
    for m in MODULES:
        src = (ROOT / f"wallfloor/{m}.py").read_text()
        code(f"#@title Source: `wallfloor/{m}.py`\nSRC = {src!r}\n"
             f"(WORK / 'wallfloor/{m}.py').write_text(SRC); print('wrote {m}.py')" if m == "__init__" else
             f"%%writefile wallfloor_work/wallfloor/{m}.py\n{src}")
    md(text("02_weights"))
    for name in ("dino_detail",):
        code(f"#@title Our trained `{name}` decoder (base64)\nopen(WORK / '{name}.pt', 'wb').write(base64.b64decode(\n"
             f"'{packed(f'weights/{name}.pt')}'))", hide=True)
    code('''
import hashlib
DINO = WORK / "dinov2_vits14_reg4_pretrain.pth"     # self-supervised backbone, 88 MB, Apache-2.0
if not DINO.exists():
    urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/" + DINO.name, DINO)
assert DINO.stat().st_size == 88291785, "incomplete download: delete the file and rerun this cell"
from wallfloor.infer import Segmenter, load_image, overlay, pick_device
from wallfloor import classical
main_model = Segmenter(WORK / "dino_detail.pt", DINO, keep_aspect=True)
fast_model = Segmenter(WORK / "dino_detail.pt", DINO, size=336, half=pick_device() != "cpu", keep_aspect=True)
print("ready on", main_model.device)''')
    md(text("03_demo"))
    smp = sorted((ROOT / "samples/inputs").glob("*.jpg"))
    code("#@title Sample images (base64)\nSAMPLES = " + repr({p.stem: base64.b64encode(p.read_bytes()).decode() for p in smp})
         + "\n(WORK / 'samples').mkdir(exist_ok=True)\nfor k, v in SAMPLES.items():\n"
           "    (WORK / 'samples' / f'{k}.jpg').write_bytes(base64.b64decode(v))\nprint(list(SAMPLES))", hide=True)
    code('''
def show(img, model=main_model, title="", save=None):
    """Original | wall mask | floor mask | overlay. Returns the two boolean masks."""
    t = time.perf_counter()
    lab, prob = model(img, clean=True)
    ms = 1e3 * (time.perf_counter() - t)
    wall, floor = lab == 1, lab == 2
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
    for a, im, name in zip(ax, (img, wall, floor, overlay(img, lab)),
                           ("input", f"wall mask ({wall.mean():.0%} of image)",
                            f"floor mask ({floor.mean():.0%} of image)", "overlay: wall blue, floor orange")):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.set_title(name, fontsize=11); a.axis("off")
    fig.suptitle(f"{title}   {ms:.0f} ms", fontsize=11); plt.tight_layout(); plt.show()
    if save:
        cv2.imwrite(f"{save}_wall.png", wall.astype(np.uint8) * 255)
        cv2.imwrite(f"{save}_floor.png", floor.astype(np.uint8) * 255)
    return wall, floor

main_model(np.zeros((480, 640, 3), np.uint8))      # warm-up, so the timings below are representative
for p in sorted((WORK / "samples").glob("*.jpg"))[:6]:
    show(load_image(p), title=p.stem)''')
    md("### Run it on your own photo\nIn Colab this opens an upload dialog. Elsewhere, set `IMAGE_PATH`. "
       "Masks are saved as full-resolution PNGs (255 = region).")
    code('''
IMAGE_PATH = ""  #@param {type:"string"}
paths = [IMAGE_PATH] if IMAGE_PATH else []
if not paths and "google.colab" in sys.modules and not os.environ.get("NO_UPLOAD"):
    from google.colab import files
    paths = list(files.upload())
if not paths:
    print("No image given: skipping. Upload one, or set IMAGE_PATH.")
for p in paths:
    stem = pathlib.Path(p).stem
    show(load_image(p), title=stem, save=stem)
    print("saved", f"{stem}_wall.png", f"{stem}_floor.png")''')
    md(fill(text("04_experiments")))
    code('''
imgs = [load_image(p) for p in sorted((WORK / "samples").glob("*.jpg"))][:3]
fig, ax = plt.subplots(len(imgs), 4, figsize=(17, 4 * len(imgs)))
for r, im in enumerate(imgs):
    for c, (n, f) in enumerate({"input": None, "A: classical": lambda z: classical.segment(z)[0],
                                "C: DINOv2 + our decoder": lambda z: main_model(z, clean=True)[0],
                                "D: optimised": lambda z: fast_model(z, clean=True)[0]}.items()):
        ax[r, c].imshow(im if f is None else overlay(im, f(im))); ax[r, c].axis("off"); ax[r, c].set_title(n)
plt.tight_layout(); plt.show()''')
    md(fill(text("05_speed")))
    code('''
def bench(f, n=20):
    im = cv2.resize(imgs[0], (1024, 768)); t = []
    for i in range(n + 3):
        t0 = time.perf_counter(); f(im); t.append(1e3 * (time.perf_counter() - t0))
    return np.median(t[3:])
if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
N = 20 if torch.cuda.is_available() else 5
for n, f in {"A classical (CPU)": lambda z: classical.segment(z), "C main": main_model, "D optimised": fast_model}.items():
    ms = bench(f, N)
    mem = f"   peak GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MB" if torch.cuda.is_available() else ""
    print(f"{n:20s} {ms:7.1f} ms per 1024x768 image{mem}")''')
    md(fill(text("06_failures")))
    fig = base64.b64encode((ROOT / "results/figures/failures.jpg").read_bytes()).decode()
    cells[-1]["attachments"] = {"failures.jpg": {"image/jpeg": fig}}
    md(fill(text("07_discussion")))
    md(text("08_training"))
    code('(WORK / "scripts").mkdir(exist_ok=True)\nprint("folder ready")')
    for f in ("download", "train"):
        code(f"%%writefile wallfloor_work/scripts/{f}.py\n" + (ROOT / f"scripts/{f}.py").read_text())
    code("""
RUN_TRAINING = False  #@param {type:"boolean"}
if RUN_TRAINING:
    ext = WORK / "weights/external"; ext.mkdir(parents=True, exist_ok=True); (WORK / "results").mkdir(exist_ok=True)
    if not (ext / DINO.name).exists():
        os.symlink(DINO.resolve(), ext / DINO.name)
    if not (WORK / "data/ADEChallengeData2016").exists():
        subprocess.check_call([sys.executable, "scripts/download.py"], cwd=WORK)
    subprocess.check_call([sys.executable, "scripts/train.py", "--model", "dino_detail,dino_linear,dino_fast",
                           "--epochs", "5", "--workers", "2", *os.environ.get("TRAIN_ARGS", "").split()], cwd=WORK)
else:
    print("Skipped. Set RUN_TRAINING = True to retrain (needs a GPU runtime and a 967 MB download).")""")
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"}})
    out = ROOT / "notebooks/wall_floor_segmentation.ipynb"
    nbf.validate(nb); nbf.write(nb, out)
    print(out, f"{out.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
