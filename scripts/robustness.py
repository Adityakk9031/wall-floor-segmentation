"""Stress test on dev: the same photos and labels under conditions a phone user would produce."""
import json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.figures import ROOT, segmenter
from wallfloor.data import read, splits
from wallfloor.metrics import confusion, scores


def tilt(deg):
    def f(im, gt):
        h, w = gt.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        return (cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT_101),
                cv2.warpAffine(gt, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=255))
    return f


def dark(im, gt):
    x = (im / 255.0) ** 2.2 * 0.35                      # about 1.5 stops under-exposed, plus sensor noise
    return np.clip((x + np.random.default_rng(0).normal(0, 0.02, im.shape)) * 255, 0, 255).astype(np.uint8), gt


def blur(im, gt):
    k = max(3, int(min(gt.shape) * 0.015) | 1)
    im = cv2.GaussianBlur(im, (k, k), 0)
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], 1), gt


def portrait(im, gt):
    h, w = gt.shape
    c = min(w, int(h * 0.6)); x = (w - c) // 2
    return im[:, x:x + c], gt[:, x:x + c]


COND = {"Original": lambda a, b: (a, b), "Dark and noisy": dark, "Blurred, strong JPEG": blur,
        "Tilted 10 degrees": tilt(10), "Tilted 25 degrees": tilt(25), "Upside down": lambda a, b: (a[::-1].copy(), b[::-1].copy()),
        "Portrait crop": portrait}

if __name__ == "__main__":
    seg, out = segmenter(sys.argv[1] if len(sys.argv) > 1 else "dino_sharp"), {k: np.zeros((3, 3), int) for k in COND}
    seg.keep_aspect = True
    for it in splits(ROOT / "data/ADEChallengeData2016")[1][:125]:
        im, gt = read(it)
        for k, f in COND.items():
            a, b = f(im, gt)
            out[k] += confusion(seg(a, clean=True)[0], b)
    res = {k: scores(v) for k, v in out.items()}
    for k, s in res.items():
        print(f"{k:24s} wall {s['iou_wall']:.3f} floor {s['iou_floor']:.3f} mean {s['miou_wf']:.3f}")
    (ROOT / "results/robustness.json").write_text(json.dumps(res, indent=1))
