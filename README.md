# Wall and floor segmentation of interior photos

Takes one interior photo and returns a pixel mask for wall and one for floor. Built for a computer vision take-home assignment.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Adityakk9031/wall-floor-segmentation/blob/main/notebooks/wall_floor_segmentation.ipynb)

**Notebook:** [notebooks/wall_floor_segmentation.ipynb](notebooks/wall_floor_segmentation.ipynb) runs top to bottom in a fresh Colab. It contains our code and trained decoder weights, and downloads only the public 88 MB DINOv2 backbone. No API key is needed.

## Approach

Each pixel is labelled wall, floor or other. A frozen, general-purpose backbone (DINOv2 ViT-S/14, trained by self-supervision without any masks) describes the image patches. A 0.46M-parameter decoder, designed here and trained from random weights, combines those descriptions with fine edges from the photo. The brief rules out pre-trained segmentation models. DINOv2 is not one, and a U-Net trained entirely from scratch is included for comparison.

## Results

675 indoor photos from the official ADE20K validation set, never used for training or tuning:

| Method | Wall IoU | Floor IoU | Mean IoU (95% CI) | Boundary F wall / floor |
|---|---|---|---|---|
| Reference: position only, ignores the image | 0.369 | 0.362 | 0.366 (0.354–0.377) | 0.013 / 0.080 |
| A. Classical: superpixels + geometry + graph smoothing | 0.439 | 0.375 | 0.407 (0.391–0.423) | 0.327 / 0.255 |
| B. U-Net from random initialisation | 0.649 | 0.657 | 0.653 (0.632–0.671) | 0.495 / 0.413 |
| C0. DINOv2 features + linear classifier (ablation) | 0.748 | 0.805 | 0.777 (0.761–0.790) | 0.490 / 0.545 |
| **C. DINOv2 features + our decoder (main)** | 0.812 | 0.848 | 0.830 (0.815–0.843) | 0.685 / 0.702 |
| **D. Optimised C: 336 px input, half precision** | 0.797 | 0.835 | 0.816 (0.800–0.830) | 0.640 / 0.643 |
| Rejected: C with 8 of 12 backbone blocks | 0.751 | 0.810 | 0.780 (0.763–0.796) | 0.604 / 0.636 |

![IoU by method](results/figures/iou.png)

- **Colour and geometry are not enough.** The classical method barely beats guessing from pixel position.
- **General visual knowledge matters most.** The same photos train a much weaker model when it starts from nothing.
- **Our decoder matters too.** It beats a linear classifier on the same features, most of all at the outlines.
- **Cheaper without losing much.** A smaller input with half precision beats removing backbone layers, on both accuracy and computation.

## Speed and memory

Apple M4, one 1024×768 photo, including resizing and post-processing:

| Configuration | Device | Median ms | p90 ms | GMACs | Weights MB | Peak process MB | GPU MB |
|---|---|---|---|---|---|---|---|
| A classical | CPU | 34.4 | 37.9 | – | – | 372 | – |
| B U-Net, 320 px | MPS | 13.4 | 13.7 | 4.3 | 19 | 526 | 83 |
| C main, 448 px | MPS | 47.8 | 49.7 | 34.4 | 86 | 642 | 179 |
| C, 448 px, fp16 | MPS | 40.6 | 41.5 | 34.4 | 43 | 654 | 131 |
| 8 of 12 blocks, 448 px | MPS | 35.7 | 35.9 | 23.8 | 59 | 660 | 179 |
| **D optimised, 336 px, fp16 on GPU** | MPS | 25.7 | 26.7 | 17.0 | 43 | 639 | 131 |
| B U-Net, 320 px | CPU | 33.6 | 37.3 | 4.3 | 19 | 556 | – |
| C main, 448 px | CPU | 101.2 | 101.8 | 34.4 | 86 | 655 | – |
| 8 of 12 blocks, 448 px | CPU | 76.9 | 77.5 | 23.8 | 59 | 670 | – |
| **D optimised, 336 px, fp16 on GPU** | CPU | 55.3 | 56.3 | 17.0 | 86 | 591 | – |

## Robustness

| Condition (125 dev photos) | Wall IoU | Floor IoU | Mean IoU |
|---|---|---|---|
| Original | 0.811 | 0.861 | 0.836 |
| Dark and noisy | 0.801 | 0.823 | 0.812 |
| Blurred, strong JPEG | 0.797 | 0.850 | 0.824 |
| Tilted 10 degrees | 0.804 | 0.836 | 0.820 |
| Tilted 25 degrees | 0.774 | 0.812 | 0.793 |
| Upside down | 0.741 | 0.000 | 0.370 |
| Portrait crop | 0.822 | 0.859 | 0.841 |

The camera must be roughly upright. Upside-down photos lose the floor completely.

## Failure cases

![Failure cases](results/figures/failures.jpg)

Murals, patterned textiles on walls, dark windows, close-ups and mirrors cause most of the errors we inspected. Some low scores come from wrong labels (last row). The notebook explains each case.

## Sample results

Ten test photos drawn at random (not hand-picked). Files are in `samples/inputs` and `samples/outputs`.

![Samples](results/figures/samples.jpg)

## Reproduce

```bash
uv venv --python 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt
.venv/bin/python scripts/download.py            # ADE20K, 967 MB
curl -L --create-dirs -o weights/external/dinov2_vits14_reg4_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth
sh scripts/train_all.sh                         # trains every learned model
.venv/bin/python scripts/ablate.py              # design choices, on dev
bash scripts/test_all.sh                        # final test scores
.venv/bin/python scripts/robustness.py
.venv/bin/python scripts/benchmark_all.py       # use "cuda cpu" as arguments on an NVIDIA machine
.venv/bin/python scripts/make_outputs.py
.venv/bin/python scripts/build_notebook.py && .venv/bin/python scripts/build_readme.py
```

| Path | Content |
|---|---|
| `wallfloor/` | Data, metrics, models, inference, classical method |
| `scripts/` | Training, evaluation, benchmarks, notebook builder |
| `results/` | Raw numbers behind every table |
| `weights/` | Decoder and U-Net weights trained here |

## Disclosure

- **External model:** DINOv2 ViT-S/14 with registers (Meta, Apache-2.0), frozen. Not a segmentation model.
- **Dataset:** ADE20K SceneParsing (MIT CSAIL), indoor scenes. Images are for non-commercial research and education.
- **Libraries:** PyTorch, NumPy, OpenCV, scikit-image, Matplotlib.
- **AI tools:** Claude Code (Anthropic) was used to write code, run the experiments and draft the text.
- No segmentation API, cloud service or pre-trained segmentation model was used.
