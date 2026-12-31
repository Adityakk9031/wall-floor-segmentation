"""Pixel confusion, region IoU and boundary F-score."""
import cv2
import numpy as np

NAMES = ["other", "wall", "floor"]


def confusion(pred, gt):
    ok = gt < 3
    return np.bincount(gt[ok].astype(int) * 3 + pred[ok], minlength=9).reshape(3, 3)


def scores(cm):
    tp = np.diag(cm).astype(float)
    pred, gt = cm.sum(0), cm.sum(1)
    iou = tp / np.maximum(pred + gt - tp, 1)
    out = {f"iou_{n}": iou[i] for i, n in enumerate(NAMES)}
    out["miou_wf"] = (iou[1] + iou[2]) / 2          # headline number: wall and floor only
    for i, n in ((1, "wall"), (2, "floor")):
        out[f"precision_{n}"] = tp[i] / max(pred[i], 1)
        out[f"recall_{n}"] = tp[i] / max(gt[i], 1)
    out["pixel_acc"] = tp.sum() / cm.sum()
    return {k: float(v) for k, v in out.items()}


def boundary_counts(pred, gt, cls, tol=0.0075):
    """(matched pred, pred, matched gt, gt) contour pixels within tol * image diagonal.
    Contours next to unlabelled pixels are skipped, because their true position is unknown."""
    k = np.ones((3, 3), np.uint8)
    edge = lambda m: (m - cv2.erode(m, k, borderType=cv2.BORDER_REPLICATE)) > 0
    r = max(1, int(round(tol * np.hypot(*gt.shape))))
    known = cv2.dilate((gt == 255).astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) == 0
    p = edge((pred == cls).astype(np.uint8)) & known
    g = edge((gt == cls).astype(np.uint8)) & known
    dist = lambda e: cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5)
    mp = (p & (dist(g) <= r)).sum() if g.any() else 0
    mg = (g & (dist(p) <= r)).sum() if p.any() else 0
    return np.array([mp, p.sum(), mg, g.sum()], float)


def boundary_f(c):
    pr, rc = c[0] / max(c[1], 1), c[2] / max(c[3], 1)
    return 2 * pr * rc / max(pr + rc, 1e-9)


def bootstrap_ci(cms, n=1000, seed=0):
    """95% CI of miou_wf, resampling whole images (pixels within an image are not independent)."""
    cms, rng = np.asarray(cms), np.random.default_rng(seed)
    v = [scores(cms[rng.integers(0, len(cms), len(cms))].sum(0))["miou_wf"] for _ in range(n)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
