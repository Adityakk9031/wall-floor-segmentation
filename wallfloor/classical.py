"""Approach A: no learning. Superpixels + room-geometry seeds + colour models + graph smoothing.

1. SLIC superpixels in CIELAB.
2. Seeds from a perspective prior: with a roughly level camera the floor touches the bottom of the
   frame and walls fill the middle band.
3. A Gaussian colour/texture model per region is fitted to its seeds (Mahalanobis distance).
4. Energy per superpixel s and label l:
       U_s(l) = 0.5 * d_l(x_s)^2 - log prior_l(y_s, x_s)
   smoothed over the region adjacency graph with contrast weights
       w_st = exp(-||c_s - c_t||^2 / 2 sigma^2)
   by mean-field-style iterations, so labels spread across similar neighbours but stop at edges.
"""
import cv2
import numpy as np
from skimage.segmentation import slic

PARAMS = dict(n_segments=350, compactness=20.0, sigma=9.0, pairwise=1.5, iters=8,
              other_cost=8.0, prior_weight=3.5)     # chosen on dev by scripts/tune_classical.py


def _features(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    g = lab[..., 0]
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return lab, np.dstack([np.abs(gx), np.abs(gy)])


def _priors(y, x):
    """Soft location priors for other, wall, floor on normalised coordinates."""
    floor = 1 / (1 + np.exp(-(y - 0.72) / 0.06))
    ceil = 1 / (1 + np.exp((y - 0.10) / 0.04))
    wall = (1 - floor) * (1 - 0.6 * ceil)
    other = np.full_like(y, 0.35) + 0.25 * np.exp(-((y - 0.65) ** 2) / 0.03 - ((x - 0.5) ** 2) / 0.08)
    p = np.stack([other, wall, floor], 1)
    return p / p.sum(1, keepdims=True)


def segment(img, long_side=320, **kw):
    P = {**PARAMS, **kw}
    H, W = img.shape[:2]
    s = long_side / max(H, W)
    small = cv2.resize(img, (max(16, int(W * s)), max(16, int(H * s))), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    lab, grad = _features(small)
    sp = slic(small, n_segments=P["n_segments"], compactness=P["compactness"], start_label=0,
              channel_axis=2)
    n = sp.max() + 1
    cnt = np.bincount(sp.ravel(), minlength=n).astype(np.float32)
    mean = lambda a: np.bincount(sp.ravel(), a.ravel(), minlength=n) / cnt
    yy, xx = np.mgrid[0:h, 0:w]
    y, x = mean(yy / h), mean(xx / w)
    col = np.stack([mean(lab[..., i]) for i in range(3)], 1)
    tex = np.stack([mean(grad[..., i]) for i in range(2)], 1)
    feat = np.hstack([col * [0.6, 1.5, 1.5], tex * 0.5])   # lightness down-weighted: shading varies

    prior = _priors(y, x)
    flat = tex.sum(1)
    unary = np.zeros((n, 3), np.float32)
    unary[:, 0] = P["other_cost"]
    for l, band in ((1, (y > 0.12) & (y < 0.55)), (2, (y > 0.86) & (np.abs(x - 0.5) < 0.4))):
        idx = np.flatnonzero(band)
        if len(idx) < 4:
            idx = np.argsort(-prior[:, l])[:8]
        idx = idx[flat[idx] <= np.percentile(flat[idx], 60)]        # prefer untextured seeds
        med = np.median(feat[idx], 0)                                # robust centre
        d = np.linalg.norm(feat[idx] - med, axis=1)
        core = feat[idx[d <= np.percentile(d, 70)]]
        var = core.var(0) + np.array([20, 8, 8, 4, 4.0])
        unary[:, l] = 0.5 * (((feat - core.mean(0)) ** 2) / var).sum(1)
    unary = np.minimum(unary, 25) - P["prior_weight"] * np.log(prior + 1e-6)

    a = np.concatenate([sp[:, :-1].ravel(), sp[:-1].ravel()])
    b = np.concatenate([sp[:, 1:].ravel(), sp[1:].ravel()])
    k = a != b
    W_ = np.zeros((n, n), np.float32)
    np.add.at(W_, (a[k], b[k]), 1)
    W_ = W_ + W_.T
    W_ *= np.exp(-((col[:, None] - col[None]) ** 2).sum(2) / (2 * P["sigma"] ** 2))
    W_ /= W_.sum(1, keepdims=True) + 1e-6
    q = np.exp(-(unary - unary.min(1, keepdims=True)))
    q /= q.sum(1, keepdims=True)
    for _ in range(P["iters"]):
        e = unary - P["pairwise"] * (W_ @ q)
        q = np.exp(-(e - e.min(1, keepdims=True)))
        q /= q.sum(1, keepdims=True)
    prob = q[sp].astype(np.float32)
    prob = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
    return prob.argmax(2).astype(np.uint8), prob
