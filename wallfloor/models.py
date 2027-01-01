"""Networks. The ViT is our own implementation of the DINOv2 ViT-S/14 graph (with register tokens),
so only the public *self-supervised* weights are external. Nothing here has ever been trained on
segmentation labels except the parts we train ourselves."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- frozen backbone
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.qkv, self.proj = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))


class Mlp(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Scale(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.attn, self.mlp = Attention(d, heads), Mlp(d)
        self.ls1, self.ls2 = Scale(d), Scale(d)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class ViTS14(nn.Module):
    def __init__(self, d=384, depth=12, heads=6, regs=4, taps=(5, 11)):
        super().__init__()
        self.taps, self.regs = taps, regs
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.register_tokens = nn.Parameter(torch.zeros(1, regs, d))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, d))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, d, 14, 14)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self._pos = {}

    def load_dinov2(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd.pop("mask_token", None)                 # only used by the self-supervised objective
        self.load_state_dict(sd, strict=True)
        return self

    def pos(self, h, w):
        """Bicubic resampling of the learned 37x37 position grid (cached per size)."""
        key = (h, w, self.pos_embed.device, self.pos_embed.dtype)
        if key not in self._pos:
            g = self.pos_embed[:, 1:].detach().float().cpu().reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
            if (h, w) != (37, 37):
                g = F.interpolate(g, (h, w), mode="bicubic", antialias=True, align_corners=False)
            self._pos[key] = g.flatten(2).transpose(1, 2).to(self.pos_embed)
        return self._pos[key]

    def forward(self, x):
        x = self.patch_embed.proj(x)
        B, D, h, w = x.shape
        x = x.flatten(2).transpose(1, 2) + self.pos(h, w)
        cls = self.cls_token + self.pos_embed[:, :1]
        x = torch.cat([cls.expand(B, -1, -1), self.register_tokens.expand(B, -1, -1), x], 1)
        out = []
        for i, b in enumerate(self.blocks[:max(self.taps) + 1]):
            x = b(x)
            if i in self.taps:
                out.append(self.norm(x)[:, 1 + self.regs:].transpose(1, 2).reshape(B, D, h, w))
        return torch.cat(out, 1)

    def tap(self, f, taps):
        """Select a subset of tapped layers from the concatenated output (shared-backbone training)."""
        return torch.cat([f[:, 384 * self.taps.index(t):384 * (self.taps.index(t) + 1)] for t in taps], 1)


# ---------------------------------------------------------------- trainable parts
def conv(i, o, k=3, s=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False),
                         nn.GroupNorm(8, o), nn.GELU())


def coords(x):
    """Normalised (x, y) channels: the decoder may use 'height in frame' explicitly."""
    B, _, h, w = x.shape
    ys = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(B, 1, h, w)
    xs = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(B, 1, h, w)
    return torch.cat([xs, ys], 1)


class LinearHead(nn.Module):
    """Ablation: a 1x1 classifier on patch features. Shows what the features alone contain."""

    def __init__(self, c_in):
        super().__init__()
        self.out = nn.Conv2d(c_in, 3, 1)

    def forward(self, f, img):
        return self.out(f)


class DetailDecoder(nn.Module):
    """Semantics come from 14-px patches; edges come from a small RGB stem we train from scratch.
    Patch features are upsampled to stride 8 then stride 4, fused with the stem at each scale."""

    def __init__(self, c_in, d=96):
        super().__init__()
        self.s2 = conv(3, 24, 3, 2)
        self.s4 = conv(24, 48, 3, 2)
        self.s8 = conv(48, 64, 3, 2)
        self.drop = nn.Dropout2d(0.1)
        self.reduce = conv(c_in + 2, d, 1)
        self.ctx = conv(d, d, 5, g=d)
        self.f8 = nn.Sequential(conv(d + 64, d), conv(d, d))
        self.f4 = nn.Sequential(conv(d + 48, 64), conv(64, 64))
        self.out = nn.Conv2d(64, 3, 1)

    def forward(self, f, img):
        a = self.s4(self.s2(img))
        b = self.s8(a)
        x = self.reduce(torch.cat([self.drop(f), coords(f)], 1))
        x = x + self.ctx(x)
        up = lambda t, r: F.interpolate(t, r.shape[-2:], mode="bilinear", align_corners=False)
        x = self.f8(torch.cat([up(x, b), b], 1))
        x = self.f4(torch.cat([up(x, a), a], 1))
        return self.out(x)


class SharpDecoder(DetailDecoder):
    """DetailDecoder plus one more fusion step at stride 2, so that chair legs and lamp cords (a few
    pixels wide) still exist on the output grid. Trained with extra loss weight near outlines."""

    def __init__(self, c_in, d=96):
        super().__init__(c_in, d)
        self.f2 = nn.Sequential(conv(64 + 24, 32), conv(32, 32))
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, f, img):
        e = self.s2(img)
        a = self.s4(e)
        b = self.s8(a)
        x = self.reduce(torch.cat([self.drop(f), coords(f)], 1))
        x = x + self.ctx(x)
        up = lambda t, r: F.interpolate(t, r.shape[-2:], mode="bilinear", align_corners=False)
        x = self.f8(torch.cat([up(x, b), b], 1))
        x = self.f4(torch.cat([up(x, a), a], 1))
        return self.out(self.f2(torch.cat([up(x, e), e], 1)))


HEADS = {"linear": LinearHead, "detail": DetailDecoder, "sharp": SharpDecoder}


class DinoSeg(nn.Module):
    def __init__(self, head="detail", taps=(5, 11)):
        super().__init__()
        self.backbone = ViTS14(taps=taps)
        self.backbone.requires_grad_(False)
        c = 384 * len(taps)
        self.head = HEADS[head](c)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            f = self.backbone(x)
        return self.head(f, x)


class UNet(nn.Module):
    """Approach B: random initialisation, no external weights at all. Logits at stride 2."""

    def __init__(self, w=(32, 64, 128, 192, 256)):
        super().__init__()
        self.stem = conv(3, w[0], 3, 2)
        self.down = nn.ModuleList(nn.Sequential(conv(a, b, 3, 2), conv(b, b)) for a, b in zip(w, w[1:]))
        self.mid = nn.Sequential(conv(w[-1] + 2, w[-1]), conv(w[-1], w[-1]))
        self.up = nn.ModuleList(nn.Sequential(conv(b + a, a), conv(a, a))
                                for a, b in reversed(list(zip(w, w[1:]))))
        self.out = nn.Conv2d(w[0], 3, 1)

    def forward(self, x):
        skips, x = [], self.stem(x)
        for d in self.down:
            skips.append(x)
            x = d(x)
        x = self.mid(torch.cat([x, coords(x)], 1))
        for u, s in zip(self.up, reversed(skips)):
            x = u(torch.cat([F.interpolate(x, s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.out(x)


DINO = {"dino_linear": ("linear", (5, 11)),     # ablation: features only
        "dino_detail": ("detail", (5, 11)),     # stride-4 decoder
        "dino_sharp": ("sharp", (5, 11)),       # stride-2 decoder, outline-weighted loss
        "dino_fast": ("detail", (3, 7))}        # optimised: blocks 9-12 are never run


def build(name):
    return UNet() if name == "unet" else DinoSeg(*DINO[name])


class SharedDino(nn.Module):
    """Trains several heads on one frozen forward pass. Heads share no parameters, so each gets
    exactly the gradient it would get alone, on identical batches."""

    def __init__(self, names):
        super().__init__()
        self.names = names
        self.backbone = ViTS14(taps=tuple(sorted({t for n in names for t in DINO[n][1]})))
        self.backbone.requires_grad_(False)
        self.heads = nn.ModuleDict({n: build(n).head for n in names})

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def features(self, x):
        return self.backbone(x.to(self.backbone.pos_embed.dtype)).float()       # backbone may be fp16

    def head(self, n, f, x):
        return self.heads[n](self.backbone.tap(f, DINO[n][1]), x)

    def forward(self, x):
        f = self.features(x)
        return {n: self.head(n, f, x) for n in self.names}


def outline_weight(y, extra=3.0, r=2):
    """1 everywhere, 1 + extra within r pixels of a true label change (unlabelled pixels ignored)."""
    z = y.float()[:, None]
    ok = (z != 255).float()
    hi = F.max_pool2d(z * ok, 2 * r + 1, 1, r)
    lo = -F.max_pool2d(-(z * ok + 9 * (1 - ok)), 2 * r + 1, 1, r)
    return 1 + extra * ((hi != lo) & (lo < 9)).float()[:, 0]


def loss_fn(logits, y, outline=False):
    """Cross-entropy + soft Dice on wall and floor. CE gives calibrated per-pixel gradients; Dice
    directly targets region overlap, so a small floor counts as much as a large wall."""
    logits = F.interpolate(logits.float(), y.shape[-2:], mode="bilinear", align_corners=False)
    ok = (y != 255).float()
    if outline:
        w = outline_weight(y) * ok
        ce = (F.cross_entropy(logits, y, ignore_index=255, reduction="none") * w).sum() / w.sum().clamp(min=1)
    else:
        ce = F.cross_entropy(logits, y, ignore_index=255)
    p, dice = logits.softmax(1), 0.0
    for c in (1, 2):
        t = (y == c).float()
        dice = dice + 1 - (2 * (p[:, c] * t).sum() + 1) / (((p[:, c] + t) * ok).sum() + 1)
    return ce + 0.5 * dice
