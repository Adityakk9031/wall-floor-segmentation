# Wall and floor segmentation of interior photos

Takes one interior photo and returns a pixel mask for wall and one for floor. Built for a computer vision take-home assignment.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Adityakk9031/wall-floor-segmentation/blob/main/notebooks/wall_floor_segmentation.ipynb)

**Notebook:** [notebooks/wall_floor_segmentation.ipynb](notebooks/wall_floor_segmentation.ipynb) runs top to bottom in a fresh Colab. It contains our code, and downloads our trained decoder (2 MB), the sample photos and the public DINOv2 backbone (88 MB). No API key is needed.

## Approach

Each pixel is labelled wall, floor or other. Rugs count as floor, as in the sample masks supplied with the task. A frozen, general-purpose backbone (DINOv2 ViT-S/14, trained by self-supervision without any masks) describes the image patches. A 0.49M-parameter decoder, designed here and trained from random weights, combines those descriptions with fine edges from the photo. The brief rules out pre-trained segmentation models. DINOv2 is not one, and a U-Net trained entirely from scratch is included for comparison.

## Results

675 indoor photos from the official ADE20K validation set, never used for training or tuning:

| Method | Wall IoU | Floor IoU | Mean IoU (95% CI) | Boundary F wall / floor |
|---|---|---|---|---|
| Reference: position only, ignores the image | 0.369 | 0.407 | 0.388 (0.378–0.397) | 0.013 / 0.079 |
| A. Classical: superpixels + geometry + graph smoothing | 0.440 | 0.404 | 0.422 (0.408–0.435) | 0.336 / 0.233 |
| B. U-Net from random initialisation | 0.648 | 0.711 | 0.680 (0.661–0.695) | 0.492 / 0.421 |
| C0. DINOv2 features + linear classifier (ablation) | 0.748 | 0.867 | 0.807 (0.797–0.817) | 0.493 / 0.583 |
| C1. DINOv2 + simpler decoder (ablation) | 0.814 | 0.901 | 0.858 (0.848–0.866) | 0.686 / 0.743 |
| **C. DINOv2 features + our sharp decoder (main)** | 0.819 | 0.907 | 0.863 (0.854–0.872) | 0.703 / 0.774 |
| **D. Optimised C: 336 px input, half precision** | 0.806 | 0.897 | 0.852 (0.842–0.860) | 0.678 / 0.729 |
| Rejected: C1 with 8 of 12 backbone blocks | 0.752 | 0.865 | 0.808 (0.795–0.820) | 0.609 / 0.672 |

![IoU by method](results/figures/iou.png)

- **Colour and geometry are not enough.** The classical method barely beats guessing from pixel position.
- **General visual knowledge matters most.** The same photos train a much weaker model when it starts from nothing.
- **Our decoder matters too.** It beats a linear classifier on the same features, most of all at the outlines. Doubling its output resolution and weighting the outlines (C1 to C) helped again.
- **About 1.9 times faster for 0.011 IoU.** A smaller input with half precision beats removing backbone layers, on both accuracy and computation.

## Speed and memory

Free Colab machine with a Tesla T4, one 1024×768 photo, including resizing and post-processing:

| Configuration | Device | Median ms | p90 ms | GMACs | Weights MB | Peak process MB | GPU MB |
|---|---|---|---|---|---|---|---|
| A classical | CPU | 223.0 | 250.9 | – | – | 652 | – |
| B U-Net, 320 px | CUDA | 38.7 | 41.1 | 4.3 | 19 | 1070 | 46 |
| C main, 448 px | CUDA | 65.8 | 98.5 | 36.1 | 86 | 1110 | 148 |
| C, 448 px, fp16 | CUDA | 60.1 | 67.4 | 36.1 | 43 | 1256 | 88 |
| 8 of 12 blocks, 448 px | CUDA | 56.6 | 58.5 | 23.8 | 59 | 1111 | 123 |
| **D optimised, 336 px, fp16 on GPU** | CUDA | 34.9 | 37.3 | 18.0 | 43 | 1257 | 86 |
| B U-Net, 320 px | CPU | 204.3 | 223.8 | 4.3 | 19 | 698 | – |
| C main, 448 px | CPU | 803.6 | 1139.0 | 36.1 | 86 | 818 | – |
| 8 of 12 blocks, 448 px | CPU | 528.8 | 745.2 | 23.8 | 59 | 796 | – |
| **D optimised, 336 px, fp16 on GPU** | CPU | 414.4 | 428.8 | 18.0 | 86 | 795 | – |

## Robustness

| Condition (125 dev photos) | Wall IoU | Floor IoU | Mean IoU |
|---|---|---|---|
| Original | 0.820 | 0.926 | 0.873 |
| Dark and noisy | 0.807 | 0.898 | 0.853 |
| Blurred, strong JPEG | 0.807 | 0.919 | 0.863 |
| Tilted 10 degrees | 0.815 | 0.917 | 0.866 |
| Tilted 25 degrees | 0.782 | 0.874 | 0.828 |
| Upside down | 0.756 | 0.000 | 0.378 |
| Portrait crop | 0.822 | 0.922 | 0.872 |

The camera must be roughly upright. Upside-down photos lose the floor completely.

## Failure cases

![Failure cases](results/figures/failures.jpg)

Sloping attic walls, murals, dark rooms, close-ups and lowered ceilings caused the errors shown here. Thin parts such as chair legs are only partly cut out. Some low scores come from wrong labels (last row). The notebook explains each case.

## Sample results

Ten test photos drawn at random (not hand-picked). Files are in `samples/inputs` and `samples/outputs`.

![Samples](results/figures/samples.jpg)

## Reproduce

The easiest way is [notebooks/train_on_colab.ipynb](notebooks/train_on_colab.ipynb), which continues from our saved round 3 and runs every test on a free GPU. Our own run was split the same way: rounds 1 to 3 on an Apple M4, rounds 4 and 5 and the whole U-Net on a Colab T4.

To do everything from the start:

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
