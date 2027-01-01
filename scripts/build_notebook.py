"""Builds notebooks/wall_floor_segmentation.ipynb. Prose lives in notebooks/text/*.md; tables come from
results/*.json, so numbers in the notebook cannot drift from the measurements."""
import hashlib, json, sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.tables import TABLES

MODULES = ["__init__", "data", "metrics", "models", "infer", "classical"]


RAW = "https://raw.githubusercontent.com/Adityakk9031/wall-floor-segmentation/main/"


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
import sys, os, json, time, urllib.request, pathlib
import importlib.util, subprocess
need = [p for m, p in {"cv2": "opencv-python-headless", "skimage": "scikit-image", "torch": "torch"}.items()
        if importlib.util.find_spec(m) is None]
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
import cv2, numpy as np, torch, matplotlib.pyplot as plt
WORK = pathlib.Path("wallfloor_work"); (WORK / "wallfloor").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK.resolve()))
from matplotlib_inline.backend_inline import set_matplotlib_formats
set_matplotlib_formats("jpeg")                     # light pictures keep the page responsive
print("torch", torch.__version__, "| device:", "cuda" if torch.cuda.is_available() else "cpu")''')
    md(fill(text("01_method")))
    for m in MODULES:
        src = (ROOT / f"wallfloor/{m}.py").read_text()
        code(f"#@title Source: `wallfloor/{m}.py`\nSRC = {src!r}\n"
             f"(WORK / 'wallfloor/{m}.py').write_text(SRC); print('wrote {m}.py')" if m == "__init__" else
             f"%%writefile wallfloor_work/wallfloor/{m}.py\n{src}")
    md(text("02_weights"))
    code('''
import hashlib
RAW = "RAW_URL"
def fetch(url, path, size=None, sha256=None):
    """Download once, retry on a dropped connection, and verify what arrived."""
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    good = lambda: (path.exists() and (size is None or path.stat().st_size == size) and
                    (sha256 is None or hashlib.sha256(path.read_bytes()).hexdigest() == sha256))
    for attempt in range(3):
        if path.exists() and good():
            return path
        try:
            urllib.request.urlretrieve(url, path)
        except OSError as e:
            print("retrying:", e); time.sleep(2)
    if not good():
        raise RuntimeError(f"could not download {url}: run this cell again")
    return path

# our trained decoder (2 MB) and the public self-supervised backbone (88 MB, Apache-2.0)
OURS = fetch(RAW + "weights/dino_sharp.pt", WORK / "dino_sharp.pt", sha256="SHA_OURS")
DINO = fetch("https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
             WORK / "dinov2_vits14_reg4_pretrain.pth", size=88291785)
from wallfloor.infer import Segmenter, load_image, overlay, pick_device
from wallfloor import classical
main_model = Segmenter(OURS, DINO, keep_aspect=True)
fast_model = Segmenter(OURS, DINO, size=336, half=pick_device() != "cpu", keep_aspect=True)
print("ready on", main_model.device)'''.replace("RAW_URL", RAW).replace(
        "SHA_OURS", hashlib.sha256((ROOT / "weights/dino_sharp.pt").read_bytes()).hexdigest()))
    md(text("03_demo"))
    smp = sorted(p.stem for p in (ROOT / "samples/inputs").glob("*.jpg"))
    code("SAMPLES = [" + ",\n           ".join(", ".join(repr(x) for x in smp[i:i + 4]) for i in range(0, len(smp), 4)) + "]\n"
         "for k in SAMPLES:\n    fetch(RAW + f'samples/inputs/{k}.jpg', WORK / 'samples' / f'{k}.jpg')\n"
         "print(len(SAMPLES), 'sample photos ready')")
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
gpu = torch.cuda.is_available()
for n, m in {"A classical (CPU)": None, "C main": main_model, "D optimised": fast_model}.items():
    for other in (main_model, fast_model):          # only the measured model may occupy the GPU
        other.net.to(other.device if other is m else "cpu")
    if gpu: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    f = (lambda z: m(z, clean=True)) if m else classical.segment
    ms = bench(f, 20 if gpu else 5)
    mem = f"   peak GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MB" if gpu and m else ""
    print(f"{n:20s} {ms:7.1f} ms per 1024x768 image{mem}")
for m in (main_model, fast_model): m.net.to(m.device)''')
    fail = fill(text("06_failures")).split("FAILURE_FIGURE")
    md(fail[0].strip())
    code('''
from IPython.display import Image, display      # shown by code, so that a saved copy keeps the picture
display(Image(str(fetch(RAW + "results/figures/failures.jpg", WORK / "failures.jpg"))))''')
    md(fail[1].strip())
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
    subprocess.check_call([sys.executable, "scripts/train.py", "--model", "dino_sharp,dino_detail,dino_linear,dino_fast",
                           "--epochs", "5", "--workers", "2", *os.environ.get("TRAIN_ARGS", "").split()], cwd=WORK)
else:
    print("Skipped. Set RUN_TRAINING = True to retrain (needs a GPU runtime and a 967 MB download).")""")
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"}})
    out = ROOT / "notebooks/wall_floor_segmentation.ipynb"
    longest = max(len(x) for c in cells for x in c.source.split("\n"))
    assert longest < 2000, f"a line of {longest} characters would freeze the Colab editor"
    nbf.validate(nb); nbf.write(nb, out)
    print(out, f"{out.stat().st_size / 2**20:.1f} MB, longest line", longest)


if __name__ == "__main__":
    main()
