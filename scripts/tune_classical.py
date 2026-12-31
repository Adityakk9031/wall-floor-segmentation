"""Random search of the classical method's few parameters on 120 dev images (never on test)."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wallfloor import classical
from wallfloor.data import read, splits
from wallfloor.metrics import confusion, scores

GRID = dict(n_segments=[200, 350, 600], compactness=[8.0, 12.0, 20.0], sigma=[6.0, 9.0, 14.0],
            pairwise=[1.5, 3.0, 6.0], other_cost=[2.0, 3.5, 5.0, 8.0, 12.0], prior_weight=[1.0, 2.0, 3.5])


def init():
    global DATA
    cv2.setNumThreads(1)
    DATA = []
    for it in splits(ROOT / "data/ADEChallengeData2016")[1][:120]:
        im, gt = read(it)
        s = 320 / max(gt.shape)
        sz = (int(gt.shape[1] * s), int(gt.shape[0] * s))
        DATA.append((cv2.resize(im, sz, interpolation=cv2.INTER_AREA),
                     cv2.resize(gt, sz, interpolation=cv2.INTER_NEAREST)))


def trial(kw):
    return scores(sum(confusion(classical.segment(im, **kw)[0], gt) for im, gt in DATA))


if __name__ == "__main__":
    n, rng = int(sys.argv[1]) if len(sys.argv) > 1 else 40, np.random.default_rng(0)
    trials = [dict(classical.PARAMS)] + [
        {**classical.PARAMS, **{k: v[rng.integers(len(v))] for k, v in GRID.items()}} for _ in range(n)]
    with ProcessPoolExecutor(3, initializer=init) as ex:
        res = sorted(zip(ex.map(trial, trials), range(n + 1)), key=lambda r: -r[0]["miou_wf"])
    for s, i in res[:5]:
        print(f"{s['miou_wf']:.4f} wall {s['iou_wall']:.3f} floor {s['iou_floor']:.3f}", trials[i])
    print("hand-set start:", round(next(s for s, i in res if i == 0)["miou_wf"], 4))
    (ROOT / "results/tune_classical.json").write_text(
        json.dumps([{"score": s, "params": trials[i]} for s, i in res], indent=1, default=float))
