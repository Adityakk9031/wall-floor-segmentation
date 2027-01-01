"""Markdown tables generated from results/*.json (used by the notebook and the README)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
J = lambda n: json.loads((R / n).read_text())

MODELS = [("position_prior", "Reference: position only, ignores the image"),
          ("classical", "A. Classical: superpixels + geometry + graph smoothing"),
          ("unet", "B. U-Net from random initialisation"),
          ("dino_linear", "C0. DINOv2 features + linear classifier (ablation)"),
          ("dino_detail", "C1. DINOv2 + simpler decoder (ablation)"),
          ("dino_sharp", "**C. DINOv2 features + our sharp decoder (main)**"),
          ("optimised", "**D. Optimised C: 336 px input, half precision**"),
          ("dino_fast", "Rejected: C1 with 8 of 12 backbone blocks")]


def test_table():
    out = ["| Method | Wall IoU | Floor IoU | Mean IoU (95% CI) | Boundary F wall / floor |", "|---|---|---|---|---|"]
    for n, t in MODELS:
        s = J(f"eval_test_{n}.json")["summary"]
        out.append(f"| {t} | {s['iou_wall']:.3f} | {s['iou_floor']:.3f} | {s['miou_wf']:.3f} "
                   f"({s['ci95'][0]:.3f}–{s['ci95'][1]:.3f}) | {s['bf_wall']:.3f} / {s['bf_floor']:.3f} |")
    return "\n".join(out)


def ablation_table():
    out = ["| Variation (dev set) | Mean IoU | Boundary F wall / floor |", "|---|---|---|"]
    for n, t in J("ablations.json"):
        s = J(f"eval_dev_{n}.json")["summary"]
        out.append(f"| {t} | {s['miou_wf']:.4f} | {s['bf_wall']:.3f} / {s['bf_floor']:.3f} |")
    return "\n".join(out)


def speed_table():
    out = ["| Configuration | Device | Median ms | p90 ms | GMACs | Weights MB | Peak process MB | GPU MB |",
           "|---|---|---|---|---|---|---|---|"]
    f = lambda r, k, d=0: f"{r[k]:.{d}f}" if k in r else "–"
    for r in J("benchmark.json"):
        out.append(f"| {r['name']} | {r['device'].upper()} | {f(r,'ms_median',1)} | {f(r,'ms_p90',1)} | {f(r,'gmacs',1)} "
                   f"| {f(r,'weights_mb')} | {f(r,'peak_rss_mb')} | {f(r,'gpu_mb')} |")
    return "\n".join(out)


def robustness_table():
    out = ["| Condition (125 dev photos) | Wall IoU | Floor IoU | Mean IoU |", "|---|---|---|---|"]
    for k, s in J("robustness.json").items():
        out.append(f"| {k} | {s['iou_wall']:.3f} | {s['iou_floor']:.3f} | {s['miou_wf']:.3f} |")
    return "\n".join(out)


TABLES = dict(robustness_table=robustness_table, test_table=test_table, ablation_table=ablation_table, speed_table=speed_table)
