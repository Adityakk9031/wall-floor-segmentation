#!/bin/bash
# Final test-set evaluation. MAIN (the decoder that won on dev) and all settings are fixed beforehand.
set -e
cd "$(dirname "$0")/.."
Y=${PY:-.venv/bin/python}; M=${MAIN:-dino_sharp}; E="scripts/evaluate.py --split test --clean --aspect"
for n in dino_sharp dino_detail dino_linear dino_fast; do $Y $E --name $n --ckpt weights/$n.pt --size 448; done
$Y $E --name optimised --ckpt weights/$M.pt --size 336 --half
$Y $E --name unet --ckpt weights/unet.pt --size 320
$Y scripts/evaluate.py --split test --name classical
$Y scripts/evaluate.py --split test --name position_prior
