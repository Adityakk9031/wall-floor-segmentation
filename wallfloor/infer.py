"""Image in -> full-resolution wall and floor masks out."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .data import to_tensor
from .models import build


def pick_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def guided_filter(I, p, r, eps):
    """He et al. guided filter with a grey guide. In every window q = a*I + b (ridge regression of p on I):
    a = cov(I,p) / (var(I) + eps),  b = mean(p) - a*mean(I).
    Where the photo has an edge var(I) >> eps, so the mask snaps to it; elsewhere it is smoothed."""
    box = lambda z: cv2.boxFilter(z, -1, (2 * r + 1, 2 * r + 1))
    mI, var = box(I), box(I * I) - box(I) ** 2
    out = np.empty_like(p)
    for c in range(p.shape[2]):
        mp = box(p[..., c])
        a = (box(I * p[..., c]) - mI * mp) / (var + eps)
        out[..., c] = box(a) * I + box(mp - a * mI)
    return out


def drop_specks(lab, frac=0.0008):
    """Connected components of wall/floor below `frac` of the image become 'other'."""
    out = lab.copy()
    for c in (1, 2):
        n, cc, st, _ = cv2.connectedComponentsWithStats((lab == c).astype(np.uint8), connectivity=4)
        small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < frac * lab.size)
        out[np.isin(cc, small[small > 0])] = 0
    return out


class Segmenter:
    def __init__(self, ckpt, dino=None, device=None, size=None, half=False, keep_aspect=False):
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.net = build(ck["model"])
        if ck["model"].startswith("dino"):
            self.net.backbone.load_dinov2(dino)
        missing, extra = self.net.load_state_dict(ck["state"], strict=False)
        assert not extra and all(k.startswith("backbone.") for k in missing)
        self.device, self.size, self.half = device or pick_device(), size or ck["size"], half
        self.keep_aspect = keep_aspect
        self.net.eval().to(self.device)
        if half:
            self.net.half()

    @torch.inference_mode()
    def probs(self, img, flip=False):
        """Class probabilities (h', w', 3) at network output resolution."""
        S = self.size
        w = h = S
        if self.keep_aspect:                     # same number of patches, original proportions
            r = (img.shape[1] / img.shape[0]) ** 0.5
            w, h = (max(4, round(S * k / 14)) * 14 for k in (r, 1 / r))
        x = to_tensor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA))[None].to(self.device)
        x = x.half() if self.half else x
        if flip:
            x = torch.cat([x, x.flip(3)])
        lg = self.net(x).float()
        if flip:
            lg = (lg[:1] + lg[1:].flip(3)) / 2
        if lg.shape[-1] < S // 4:
            lg = F.interpolate(lg, (h // 4, w // 4), mode="bilinear", align_corners=False)
        return lg.softmax(1)[0].permute(1, 2, 0).cpu().numpy()

    def __call__(self, img, flip=False, refine=False, clean=False):
        """img: HxWx3 RGB uint8. Returns (label map HxW with 0/1/2, probabilities HxWx3)."""
        H, W = img.shape[:2]
        p = self.probs(img, flip)
        if refine:
            s = min(1.0, 640 / max(H, W))
            h, w = max(1, round(H * s)), max(1, round(W * s))
            g = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
            p = guided_filter(g, cv2.resize(p, (w, h)), 4, 1e-3)
        p = cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)
        lab = p.argmax(2).astype(np.uint8)
        return (drop_specks(lab) if clean else lab), p


def load_image(path, max_side=2048):
    """Reads any common photo, applies EXIF rotation, caps very large phone images."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((max_side, max_side))
    return np.asarray(im)


def overlay(img, lab, alpha=0.55):
    out = img.astype(np.float32).copy()
    for c, col in ((1, (37, 125, 224)), (2, (244, 114, 48))):
        out[lab == c] = (1 - alpha) * out[lab == c] + alpha * np.array(col, np.float32)
    return out.astype(np.uint8)
