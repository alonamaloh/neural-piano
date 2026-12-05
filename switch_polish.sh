#!/bin/bash
# Stop the high-end run after its step-44000 save, then run the low-learning-rate polish to 50000.
until [ -f runs/gan04/ckpt_44000.pt ]; do sleep 30; done
sleep 30
pkill -f "^/bin/bash ./polish_run.sh"; pkill -f "^python3 train_gan.py"; pkill -f "keep_ckpts.sh runs/gan04"; sleep 10
python3 train_gan.py --data data/maestro16k --out runs/gan05 --init runs/gan04/ckpt_44000.pt \
    --w-band 10 --lr 5e-5 --lr-d 5e-5 --stop-at 50000 --log-every 50 2>&1 | grep --line-buffered -v "Warn\|rms_norm(" > runs/gan05/train.out &
sleep 30
./keep_ckpts.sh runs/gan05
wait
