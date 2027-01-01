## 1. Method

**Formulation.** Every pixel gets one of three labels: *wall*, *floor* or *other*. The "other" class matters. With only two classes, a sofa would be forced to be wall or floor. **Rugs count as floor.** ADE20K labels them separately, so we merge the two labels. This matches the sample masks supplied with the task, and suits uses such as replacing the flooring.

**Main model (C).**

```
photo ─► resize to S×S ─► frozen DINOv2 ViT-S/14 ─► features of block 6 and block 12 (S/14 grid)
                    │                                             │
                    └─► small RGB stem (trained by us) ─► edges at 1/8, 1/4, 1/2 ─► fuse, upsample ─► 3 class scores
```

* **Why a frozen general backbone?** The brief bans pre-trained *segmentation* models. DINOv2 is a general feature extractor trained by self-supervision, with no labels and no masks. It cannot output a wall or a floor. The mapping from features to wall and floor (decoder, loss, training, post-processing) is ours and starts from random weights. The from-scratch U-Net (B) shows what happens without any external weights.
* **Why not only the backbone?** Its features live on a 14-pixel grid, so edges would be blocky. A small convolutional stem looks at the photo itself and supplies the edge detail. The decoder outputs at half the input resolution, so that thin objects still cover at least a pixel.
* **Why position channels?** We append normalised $(x, y)$ to the features. Height in the frame is real evidence for "floor". Training crops shift the content, so the network cannot rely on it blindly.

### The mathematics behind the choices

**Attention gives context.** Each patch token is updated as $\mathrm{softmax}\!\left(QK^\top/\sqrt{d}\right)V$, so every patch can look at every other patch. A white patch is ambiguous alone; "white, above a skirting board, beside a door" is a wall. Its cost grows as $O(N^2)$ in the number of patches $N=(S/14)^2$, which is why input size is the main speed lever in section 5.

**Loss.** Cross-entropy plus a soft Dice term for $c\in\{\text{wall},\text{floor}\}$:

$$\mathcal L=-\frac1{|\Omega|}\sum_{i\in\Omega}\log p_{i,y_i}+\frac12\sum_c\left(1-\frac{2\sum_i p_{ic}\,t_{ic}+1}{\sum_i p_{ic}+\sum_i t_{ic}+1}\right)$$

$\Omega$ excludes unlabelled pixels. Cross-entropy gives a stable gradient at each pixel, but large regions dominate it. Dice is a ratio, so a small floor counts as much as a large wall, and it is a smooth stand-in for the IoU we report: $\mathrm{IoU}=\mathrm{Dice}/(2-\mathrm{Dice})$.

**Outline weight.** In the main model, pixels within 2 pixels of a true wall/floor/other border count 4 times in the cross-entropy. They are few but decide how clean the mask looks. Without the weight, the easy interior pixels dominate the average.

**Classical method (A).** Superpixels $s$ are assigned labels by minimising

$$E(\ell)=\sum_s\Big[\tfrac12 d_{\ell_s}(x_s)^2-\lambda\log\pi_{\ell_s}(\text{pos}_s)\Big]+\beta\sum_{s\sim t}w_{st}\,[\ell_s\neq\ell_t],\qquad w_{st}\propto e^{-\lVert c_s-c_t\rVert^2/2\sigma^2}$$

$d_\ell$ is the Mahalanobis distance to a colour and texture model fitted to seed areas: the middle band for walls, the bottom centre for floor. $\pi_\ell$ is a position prior. The last term encourages neighbours of similar colour to share a label.

**What the approach assumes.** The photo is roughly upright, taken inside a room, in ordinary visible light. Labels follow the ADE20K convention, so curtains, doors and windows are not wall. Every visible wall counts, not only the main one.
