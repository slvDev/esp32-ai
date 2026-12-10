#!/usr/bin/env bash
# The looped arm against gpu (the same compute, 3.6 times the weights, experts on the card)
# and dense (about the same weights, all in memory), with pass 1's recipe: one seed, 3,000
# steps of 32 sequences on TinyStories at vocab 4096. Then scores all three.
# Stops at the first failed run: a partial comparison is not a result.
set -euo pipefail
cd "$(dirname "$0")/../.."

run() { uv run python -m research.cardmoe.train --vocab 4096 --steps 3000 --eval-every 250 \
          --seed 0 --tag lp1 "$@"; }

run --arm loop --loop-blocks 2
run --arm gpu
run --arm dense
uv run python -m research.cardmoe.evaluate --tag lp1
echo "loop pass done"
