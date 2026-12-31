#!/bin/bash
# Final test-set evaluation. Settings were fixed on dev beforehand.
cd "$(dirname "$0")/.."
Y=${PY:-.venv/bin/python}; E="scripts/evaluate.py --split test --clean --aspect"
( $Y $E --name dino_detail --ckpt weights/dino_detail.pt --size 448
  $Y $E --name optimised --ckpt weights/dino_detail.pt --size 336 --half ) &
( $Y $E --name dino_linear --ckpt weights/dino_linear.pt --size 448
  $Y $E --name dino_fast --ckpt weights/dino_fast.pt --size 448 ) &
( $Y $E --name unet --ckpt weights/unet.pt --size 320
  $Y scripts/evaluate.py --split test --name classical
  $Y scripts/evaluate.py --split test --name position_prior ) &
wait
