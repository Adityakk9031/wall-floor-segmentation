"""Evaluate one configuration on dev or test at ORIGINAL image resolution.

python scripts/evaluate.py --split test --name dino_detail --ckpt weights/dino_detail.pt --clean"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wallfloor import classical
from wallfloor.data import read, splits
from wallfloor.metrics import bootstrap_ci, boundary_counts, boundary_f, confusion, scores


def position_prior(img):
    """Trivial reference: no image content at all."""
    y = np.arange(img.shape[0]) / img.shape[0]
    return np.repeat(np.where(y > 0.8, 2, 1).astype(np.uint8)[:, None], img.shape[1], 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", default="")
    p.add_argument("--size", type=int, default=0)
    p.add_argument("--device", default="")
    for f in ("flip", "refine", "clean", "half", "aspect"):
        p.add_argument(f"--{f}", action="store_true")
    a = p.parse_args()
    _, dv, te = splits(ROOT / "data/ADEChallengeData2016")
    items = dv if a.split == "dev" else te
    if a.ckpt:
        from wallfloor.infer import Segmenter
        seg = Segmenter(ROOT / a.ckpt, ROOT / "weights/external/dinov2_vits14_reg4_pretrain.pth",
                        a.device or None, a.size or None, a.half, a.aspect)
        predict = lambda im: seg(im, a.flip, a.refine, a.clean)[0]
    else:
        predict = position_prior if a.name == "position_prior" else lambda im: classical.segment(im)[0]

    def score(pred, gt):
        return confusion(pred, gt), [boundary_counts(pred, gt, c) for c in (1, 2)]

    t0, res = time.time(), []
    with ThreadPoolExecutor(4) as ex:                   # load + score on CPU threads, predict here
        for (im, gt) in ex.map(read, items):
            res.append(ex.submit(score, predict(im), gt))
        res = [r.result() for r in res]
    cms = np.array([r[0] for r in res])
    bd = np.array([r[1] for r in res]).sum(0)
    s = scores(cms.sum(0))
    s.update(bf_wall=boundary_f(bd[0]), bf_floor=boundary_f(bd[1]), n=len(items), ci95=bootstrap_ci(cms),
             name=a.name, split=a.split, sec=time.time() - t0)
    per = [{"id": it[0].stem, "scene": it[2], **{k: v for k, v in scores(c).items() if "iou" in k},
            "gt_wall": int(c[1].sum()), "gt_floor": int(c[2].sum()), "cm": c.tolist()}
           for it, c in zip(items, cms)]
    out = ROOT / f"results/eval_{a.split}_{a.name}.json"
    out.write_text(json.dumps({"summary": s, "images": per}, default=float))
    print(f"{a.split} {a.name:28s} n={len(items)} wall {s['iou_wall']:.4f} floor {s['iou_floor']:.4f} "
          f"mIoU {s['miou_wf']:.4f} CI [{s['ci95'][0]:.3f},{s['ci95'][1]:.3f}] BF {s['bf_wall']:.3f}/"
          f"{s['bf_floor']:.3f} acc {s['pixel_acc']:.4f} [{s['sec']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
