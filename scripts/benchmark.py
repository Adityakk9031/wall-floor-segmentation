"""Latency and memory of one configuration, in its own process so that peak memory is clean.

python scripts/benchmark.py --ckpt weights/dino_detail.pt --size 448 --device mps --half"""
import argparse, json, resource, sys, time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="")
    p.add_argument("--size", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--half", action="store_true")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--name", default="")
    a = p.parse_args()
    from wallfloor import classical
    from wallfloor.data import read, splits
    base = psutil.Process().memory_info().rss
    imgs = [cv2.resize(read(i)[0], (1024, 768)) for i in splits(ROOT / "data/ADEChallengeData2016")[1][:8]]
    out = {"name": a.name or a.ckpt or "classical", "device": a.device, "size": a.size, "half": a.half}
    if a.ckpt:
        from wallfloor.infer import Segmenter
        seg = Segmenter(ROOT / a.ckpt, ROOT / "weights/external/dinov2_vits14_reg4_pretrain.pth",
                        a.device, a.size or None, a.half)
        run = lambda im: seg(im, clean=True)
        net = seg.net
        used = [q for n, q in net.named_parameters()
                if not (n.startswith("backbone.blocks.") and int(n.split(".")[2]) > max(net.backbone.taps))]
        seg.keep_aspect = True
        out["params_m"] = sum(q.numel() for q in used) / 1e6
        out["weights_mb"] = sum(q.numel() * q.element_size() for q in used) / 2**20
    else:
        run = classical.segment
    sync = {"mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize}.get(a.device, lambda: None)
    for i in range(5):
        run(imgs[i % 8])
    t = []
    for i in range(a.n):
        sync(); t0 = time.perf_counter(); run(imgs[i % 8]); sync(); t.append(1e3 * (time.perf_counter() - t0))
    out["ms_median"], out["ms_p90"] = float(np.median(t)), float(np.percentile(t, 90))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if sys.platform == "darwin" else 1 / 1024)
    out["peak_rss_mb"], out["base_rss_mb"] = peak / 2**20, base / 2**20
    if a.device == "mps":
        out["gpu_mb"] = torch.mps.driver_allocated_memory() / 2**20
    if a.device == "cuda":
        out["gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20
    if a.ckpt:                       # last, so that counting does not disturb the numbers above
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.utils.flop_counter import FlopCounterMode
        net = net.cpu().float()
        if hasattr(net, "backbone"):
            net.backbone._pos.clear()
        with FlopCounterMode(display=False) as fc, torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
            net(torch.zeros(1, 3, seg.size, seg.size))
        out["gmacs"] = fc.get_total_flops() / 2e9
    print(json.dumps(out))


if __name__ == "__main__":
    main()
