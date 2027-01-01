"""Train the U-Net, or several DINOv2 heads on one shared frozen forward pass.

python scripts/train.py --model dino_detail,dino_linear,dino_fast --epochs 8
python scripts/train.py --model unet --epochs 24 --batch 24"""
import argparse, json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wallfloor.data import Rooms, splits
from wallfloor.metrics import confusion, scores
from wallfloor.models import SharedDino, build, loss_fn

ROOT = Path(__file__).resolve().parents[1]


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def head_state(net, name):
    """Checkpoint only what we trained; the public backbone weights are loaded separately."""
    sd = net.state_dict() if name == "unet" else {f"head.{k}": v for k, v in net.heads[name].state_dict().items()}
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--size", type=int, default=448)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int, default=0, help="use only the first N training images")
    p.add_argument("--max-steps", type=int, default=0, help="stop early (throughput check)")
    p.add_argument("--tag", default="")
    p.add_argument("--resume", action="store_true", help="continue from weights/resume_<models>.pt")
    a = p.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev, names = device(), a.model.split(",")
    tag = a.tag or "+".join(names)
    tr, dv, _ = splits(ROOT / "data/ADEChallengeData2016")
    tr = tr[:a.limit] if a.limit else tr
    net = build("unet") if names == ["unet"] else SharedDino(names)
    if names != ["unet"]:
        net.backbone.load_dinov2(ROOT / "weights/external/dinov2_vits14_reg4_pretrain.pth")
        if dev != "cpu":
            net.backbone.half()      # frozen, so fp16 is safe: features agree to cosine > 0.9999
    net.to(dev)
    kw = dict(num_workers=a.workers, persistent_workers=a.workers > 0)
    dl = DataLoader(Rooms(tr, a.size, True), a.batch, shuffle=True, drop_last=True, **kw)
    vl = DataLoader(Rooms(dv, a.size, False), a.batch, num_workers=2, persistent_workers=True)
    groups = [list(net.parameters())] if names == ["unet"] else [list(net.heads[n].parameters()) for n in names]
    params = [q for g in groups for q in g]
    outputs = lambda x: {"unet": net(x)} if names == ["unet"] else net(x)
    sizes = [a.size, a.size - 56, a.size - 112]       # multiples of 14 for the default 448
    opt = torch.optim.AdamW(params, a.lr, weight_decay=0.02)
    total, warm = a.epochs * len(dl), 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.5 + 0.5 * math.cos(math.pi * min(1, s / total))))
    print(f"{tag}: {len(tr)} train, {len(dv)} dev, {sum(q.numel() for q in params)/1e6:.2f}M trainable, "
          f"{total} steps on {dev}", flush=True)
    hist, best, step, t0 = [], {n: -1 for n in names}, 0, time.time()
    rp, first = ROOT / f"weights/resume_{tag}.pt", 0
    if a.resume and rp.exists():
        ck = torch.load(rp, map_location="cpu", weights_only=True)
        for n in names:
            (net if names == ["unet"] else net.heads[n]).load_state_dict(
                {k.removeprefix("head."): v for k, v in ck["state"][n].items()})
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        first, hist, best = ck["epoch"], ck["hist"], ck["best"]
        step = first * len(dl)
        for g in opt.param_groups:
            g["initial_lr"] = a.lr
        sched = torch.optim.lr_scheduler.LambdaLR(opt, sched.lr_lambdas[0], last_epoch=step - 1)
        random.seed(first); torch.manual_seed(first)
        print(f"resumed after epoch {first}", flush=True)
    step0 = step
    for ep in range(first, a.epochs):
        net.train(); run = 0.0
        for x, y in dl:
            x, y, S = x.to(dev), y[:, ::2, ::2].to(dev), random.choice(sizes)   # multi-scale: robust to input size
            if S != a.size:
                x = torch.nn.functional.interpolate(x, (S, S), mode="bilinear", align_corners=False)
            opt.zero_grad(set_to_none=True); loss = 0.0
            f = None if names == ["unet"] else net.features(x)
            for n in names:          # one head at a time: same gradients, but each graph is freed at once
                one = loss_fn(net(x) if f is None else net.head(n, f, x), y, outline=n == "dino_sharp")
                one.backward(); loss = loss + one.detach()
            for g in groups:
                torch.nn.utils.clip_grad_norm_(g, 1.0)
            opt.step(); sched.step(); step += 1
            if dev == "mps" and step % 25 == 0:
                torch.mps.empty_cache()              # input sizes vary, so the allocator cache would grow
            if step % 20 == 0:
                run = loss.item() if run == 0 else 0.8 * run + 0.2 * loss.item()
            if step % 100 == 0 or (a.max_steps and step % 10 == 0):
                print(f"  step {step}/{total} loss {run:.3f} {(step-step0)*a.batch/(time.time()-t0):.1f} img/s", flush=True)
            if a.max_steps and step - step0 >= a.max_steps:
                return
        net.eval(); cms = {n: np.zeros((3, 3), int) for n in names}
        with torch.inference_mode():
            for x, y in vl:
                for n, lg in outputs(x.to(dev)).items():
                    lg = torch.nn.functional.interpolate(lg.float(), y.shape[-2:], mode="bilinear")
                    cms[n] += confusion(lg.argmax(1).cpu().numpy().astype(np.uint8), y.numpy())
        for n in names:
            s = scores(cms[n]); hist.append({"model": n, "epoch": ep + 1, "loss": run, **s, "sec": time.time() - t0})
            print(f"epoch {ep+1} {n}: loss {run:.3f} dev wall {s['iou_wall']:.4f} floor {s['iou_floor']:.4f} "
                  f"mIoU {s['miou_wf']:.4f} [{time.time()-t0:.0f}s]", flush=True)
            if s["miou_wf"] > best[n]:
                best[n] = s["miou_wf"]
                torch.save({"model": n, "size": a.size, "state": head_state(net, n), "dev": s},
                           ROOT / f"weights/{n}{a.tag}.pt")
        torch.save({"state": {n: head_state(net, n) for n in names}, "opt": opt.state_dict(), "epoch": ep + 1,
                    "hist": hist, "best": best}, rp)
        (ROOT / f"results/train_{tag}.json").write_text(json.dumps(hist, indent=1))


if __name__ == "__main__":
    main()
