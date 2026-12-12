#!/bin/bash
# Sprite Maker's three training stages (as in esp32-sprite-maker/training/train.sh) for
# one kind of attention and several seeds, so retention can be compared with softmax.
#   research/retention/run.sh retention 0 1 2
#   research/retention/run.sh softmax 0 1 2
# Needs data/sprites-all and data/sprites32-bal from Sprite Maker's prepare_data.sh and
# train.sh's filter step.
set -e
cd "$(dirname "$0")/../.."
ATTN=$1; shift
SHAPE="--arm ple --vocab 64 --d-model 128 --ple-dim 32 --n-layers 5 --target-core 700000
       --batch-size 32 --seq-len 257 --attn $ATTN"
T=${ATTN:0:3}
for S in "$@"; do
    ESP32AI_DATA=data/sprites-all ESP32AI_ALIGN_EOT=49 ESP32AI_QAT_STEPS=0 PYTHONPATH=src \
        .venv/bin/python research/tinystories/train.py $SHAPE --seed $S --steps 12000 \
        --eval-every 1000 --tag $T-all
    ESP32AI_DATA=data/sprites32-bal ESP32AI_ALIGN_EOT=49 ESP32AI_INIT=runs/ple-$T-all-s$S.pt \
        ESP32AI_QAT_STEPS=0 PYTHONPATH=src \
        .venv/bin/python research/tinystories/train.py $SHAPE --seed $S --steps 1500 --lr 3e-4 \
        --warmup 50 --eval-every 250 --tag $T-ft
    ESP32AI_DATA=data/sprites32-bal ESP32AI_ALIGN_EOT=49 ESP32AI_INIT=runs/ple-$T-ft-s$S.pt \
        ESP32AI_QAT_STEPS=500 PYTHONPATH=src \
        .venv/bin/python research/tinystories/train.py $SHAPE --seed $S --steps 500 --lr 1e-4 \
        --warmup 20 --eval-every 250 --tag $T-qat
done
