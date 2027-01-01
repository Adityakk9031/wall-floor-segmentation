# Wall and floor segmentation of interior photos

Takes one interior photo and returns a pixel mask for wall and one for floor. Built for a computer vision take-home assignment.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Adityakk9031/wall-floor-segmentation/blob/main/notebooks/wall_floor_segmentation.ipynb)

**Notebook:** [notebooks/wall_floor_segmentation.ipynb](notebooks/wall_floor_segmentation.ipynb) runs top to bottom in a fresh Colab. It contains our code, and downloads our trained decoder (2 MB), the sample photos and the public DINOv2 backbone (88 MB). No API key is needed.

## Approach

Each pixel is labelled wall, floor or other. Rugs count as floor, as in the sample masks supplied with the task. A frozen, general-purpose backbone (DINOv2 ViT-S/14, trained by self-supervision without any masks) describes the image patches. A 0.49M-parameter decoder, designed here and trained from random weights, combines those descriptions with fine edges from the photo. The brief rules out pre-trained segmentation models. DINOv2 is not one, and a U-Net trained entirely from scratch is included for comparison.

## Results

675 indoor photos from the official ADE20K validation set, never used for training or tuning:

{{test_table}}

![IoU by method](results/figures/iou.png)

- **Colour and geometry are not enough.** The classical method barely beats guessing from pixel position.
- **General visual knowledge matters most.** The same photos train a much weaker model when it starts from nothing.
- **Our decoder matters too.** It beats a linear classifier on the same features, most of all at the outlines. Doubling its output resolution and weighting the outlines (C1 to C) helped again.
- **About 1.9 times faster for 0.011 IoU.** A smaller input with half precision beats removing backbone layers, on both accuracy and computation.

## Speed and memory

Free Colab machine with a Tesla T4, one 1024×768 photo, including resizing and post-processing:

{{speed_table}}

## Robustness

{{robustness_table}}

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
