"""Contact sheet of the worst (or random) test images for the main model: input | truth | prediction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.figures import item, load, overlay, panel, read, segmenter


def rank(name="dino_sharp"):
    """Per-image mean IoU over regions that cover at least 2% of the image in truth or prediction."""
    out = []
    for r in load(name)["images"]:
        cm = np.array(r["cm"]); v = []
        for c in (1, 2):
            u = cm[c].sum() + cm[:, c].sum() - cm[c, c]
            if u > 0.02 * cm.sum():
                v.append(cm[c, c] / u)
        if v:
            out.append((float(np.mean(v)), r["id"], r["scene"], [round(x, 2) for x in v]))
    return sorted(out)


if __name__ == "__main__":
    out, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    seg, rows = segmenter("dino_sharp"), []; seg.keep_aspect = True
    for s, i, scene, v in rank()[a:b]:
        im, gt = read(item(i))
        rows.append((f"{i[-8:]} {scene} {s:.2f}", [im, overlay(im, np.where(gt == 255, 0, gt)), overlay(im, seg(im, clean=True)[0])]))
        print(i, scene, round(s, 3), v)
    panel(rows, out, ["input", "ground truth", "prediction"])
