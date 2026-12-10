#!/usr/bin/env bash
# First pass of the card-native MoE experiment: six arms, one seed, 3,000 steps of 32
# sequences (49M tokens) on TinyStories at vocab 4096. About 11 hours on an M3 MacBook Air.
# Stops at the first failed run: a partial comparison is not a result.
set -euo pipefail
cd "$(dirname "$0")/../.."

run() { uv run python -m research.cardmoe.train --vocab 4096 --steps 3000 --eval-every 250 \
          --seed 0 --tag p1 "$@"; }

run --arm gpu
run --arm next --stick 0.1
run --arm now --stick 0.1
run --arm next --stick 0 --tag p1-nostick
run --arm fine
run --arm dense
echo "pass 1 done"
