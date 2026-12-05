#!/bin/bash
# Step 2: band-envelope loss (brighter top end), from gan03 step 38000, to step 48000.
# Step 1: same losses, learning rate 2e-4 -> 5e-5, to step 58000.
set -e
F="grep --line-buffered -v Warn\|rms_norm("
mkdir -p runs/gan04 runs/gan05
if [ ! -f runs/gan04/ckpt_48000.pt ]; then
  ./keep_ckpts.sh runs/gan04 &
  python3 train_gan.py --data data/maestro16k --out runs/gan04 --init runs/gan03/ckpt_38000.pt \
      --w-band 10 --stop-at 48000 --log-every 50 2>&1 | $F > runs/gan04/train.out
  wait
fi
./keep_ckpts.sh runs/gan05 &
python3 train_gan.py --data data/maestro16k --out runs/gan05 --init runs/gan04/ckpt.pt \
    --w-band 10 --lr 5e-5 --lr-d 5e-5 --stop-at 58000 --log-every 50 2>&1 | $F > runs/gan05/train.out
wait
