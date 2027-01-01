#!/bin/sh
# Trains every learned model in the report. One GPU, so strictly one after the other.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY scripts/train.py --model dino_sharp,dino_detail,dino_linear,dino_fast --size 448 --epochs 5 --batch 16
$PY scripts/train.py --model unet --size 320 --epochs 25 --batch 32 --lr 2e-3
