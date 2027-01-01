## 4. Experiments

### How quality was measured

* **Data.** ADE20K, restricted to indoor scene types. 6,480 photos for training and 250 for tuning ("dev"), both from the official training set. The **675 indoor photos of the official validation set are the test set**. Every setting was chosen on dev.
* **IoU for wall and for floor.** Plain pixel accuracy is misleading, because "other" fills most of a photo and is easy. IoU penalises both missed and extra pixels: $\mathrm{IoU}=\frac{TP}{TP+FP+FN}$. We pool pixels over all photos, then average wall and floor.
* **Boundary F-score.** IoU hardly notices ragged edges on large regions. This score checks only the outline: the share of outline pixels that agree with the truth within 0.75% of the image diagonal.
* **Confidence interval.** We resample whole photos 1,000 times, because pixels in one photo are not independent.
* Masks are scored at original resolution. Unlabelled pixels are skipped.

### Comparison on the test set

{{test_table}}

**What we learned**

1. **Colour and geometry alone are not enough.** The classical method barely beats a fixed "bottom fifth is floor, the rest is wall" guess. A white wall, ceiling and wardrobe have the same colour, so no colour model can separate them. The best of 31 parameter settings reached only 0.43 on dev, so the limit is the information it uses, not the settings.
2. **Learning helps, but general visual knowledge helps more.** The U-Net sees the same labelled photos, but must learn what a sofa or a door looks like from 6,480 images. DINOv2 already separates such things.
3. **Our decoder adds real value over the raw features.** Replacing it with a linear classifier (C0) keeps the same backbone but loses region accuracy, and loses even more at the outlines.
4. **Sharper output helps, mostly at the outlines.** Going from C1 to C doubles the output resolution and weights the outlines. The region score rises a little, the boundary score more. The gain held on both dev and test.

### Design choices, one change at a time

{{ablation_table}}

* **Input size** is the strongest lever: a larger input gives sharper outlines but costs time. We use 448 px. For the best possible mask, pass `size=560` or `size=672`.
* **Dropping backbone blocks was a bad trade.** Using only 8 of 12 blocks at 448 px is clearly less accurate than the full network with the same decoder (C1), and also less accurate than the main model at 336 px, which needs less computation. The last blocks carry the meaning ("this is a wall"), while resolution mostly carries edge detail.
* **Half precision** has no measurable cost.
* **The guided filter** (edge-aware smoothing) raised IoU by only 0.002 and did not clearly improve the outlines, so we left it out. The decoder already sees the photo's edges.
* **Mirroring** the image and averaging helps a little, but doubles the cost, so it stays an option (`flip=True`).
* **Removing specks** does not change the score. We keep it because it gives cleaner masks.

### Stress test

{{robustness_table}}

The same photos, altered to imitate phone pictures. Darkness, blur, slight tilt and portrait framing cost little. A strong tilt costs more. **Upside down, floor detection fails completely**, which confirms the assumption that the camera is roughly upright. `load_image` applies the EXIF rotation tag for this reason.

### The methods side by side
