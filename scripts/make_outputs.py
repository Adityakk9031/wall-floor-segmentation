"""Writes samples/ (10 randomly drawn test photos, seed 7: not cherry-picked), the failure panel and the charts."""
import json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.figures import *
from scripts.inspect_test import rank

FAIL = [("ADE_val_00001047", "1. Sloping attic wall taken for ceiling"),
        ("ADE_val_00000317", "2. Painted mural panels are missed"),
        ("ADE_val_00000523", "3. Dark windows, wood and shadow merge"),
        ("ADE_val_00001963", "4. Close-up: worktop taken for floor"),
        ("ADE_val_00001087", "5. Lowered ceiling above mirrors taken for wall"),
        ("ADE_val_00001507", "6. Label error: truth marks floor as wall")]

if __name__ == "__main__":
    seg = segmenter("dino_sharp"); seg.keep_aspect = True
    truth = lambda im, gt: overlay(im, np.where(gt == 255, 0, gt))
    ids = random.Random(7).sample(sorted(r[1] for r in rank()), 10)
    rows = []
    for i in ids:
        im, gt = read(item(i)); lab, _ = seg(im, clean=True)
        w = lambda p, a, *k: cv2.imwrite(str(ROOT / "samples" / p), a, *k)
        w(f"inputs/{i}.jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        w(f"outputs/{i}_wall.png", (lab == 1).astype(np.uint8) * 255)
        w(f"outputs/{i}_floor.png", (lab == 2).astype(np.uint8) * 255)
        w(f"outputs/{i}_overlay.jpg", overlay(im, lab)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        m = lambda c: np.repeat(((lab == c) * 255).astype(np.uint8)[..., None], 3, 2)
        rows.append((i, [im, m(1), m(2), overlay(im, lab), truth(im, gt)]))
    panel(rows, FIG / "samples.jpg", ["input", "wall mask", "floor mask", "overlay", "ground truth"])
    rows = []
    for i, t in FAIL:
        im, gt = read(item(i)); rows.append((t, [im, truth(im, gt), overlay(im, seg(im, clean=True)[0])]))
    panel(rows, FIG / "failures.jpg", ["input", "ground truth", "prediction"])
    if (ROOT / "results/eval_test_unet.json").exists():
        bars([("position_prior", "Position only"), ("classical", "A. Classical"), ("unet", "B. U-Net from scratch"),
              ("dino_linear", "C0. DINOv2 + linear"), ("dino_sharp", "C. DINOv2 + our decoder"),
              ("optimised", "D. Optimised C")], FIG / "iou.png")
