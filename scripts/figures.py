"""Sample masks, failure panel and result charts. All images come from the test split."""
import json, sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wallfloor.data import read, splits
from wallfloor.infer import Segmenter, overlay

INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": "#d9d9d9", "axes.spines.top": False,
                     "axes.spines.right": False})
FIG = ROOT / "results/figures"


def load(name, split="test"):
    return json.loads((ROOT / f"results/eval_{split}_{name}.json").read_text())


def panel(rows, path, titles):
    """rows: list of (row label, [images])"""
    n, m = len(rows), len(rows[0][1])
    fig, ax = plt.subplots(n, m, figsize=(3.6 * m, 2.75 * n), squeeze=False)
    for r, (lab, ims) in enumerate(rows):
        for c, im in enumerate(ims):
            ax[r, c].imshow(cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)); ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(titles[c], fontsize=11)
        ax[r, 0].text(0, -0.02, lab, transform=ax[r, 0].transAxes, va="top", fontsize=9.5, color=MUTED)
    fig.tight_layout(h_pad=1.6); fig.savefig(path, dpi=85, pil_kwargs={"quality": 85}); plt.close(fig)


def bars(models, path):
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(models) + 1.1))
    y = np.arange(len(models))[::-1]
    for k, off, col in (("iou_wall", 0.19, BLUE), ("iou_floor", -0.19, ORANGE)):
        v = [load(n)["summary"][k] for n, _ in models]
        ax.barh(y + off, v, 0.34, color=col, label=k[4:])
        for yy, vv in zip(y + off, v):
            ax.text(vv + 0.008, yy, f"{vv:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [t for _, t in models]); ax.set_xlim(0, 1); ax.set_xlabel("Test IoU (higher is better)")
    ax.tick_params(length=0); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, 1.16), ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def segmenter(name, size=None):
    return Segmenter(ROOT / f"weights/{name}.pt", ROOT / "weights/external/dinov2_vits14_reg4_pretrain.pth", size=size)


def item(stem):
    return next(i for i in splits(ROOT / "data/ADEChallengeData2016")[2] if i[0].stem == stem)
