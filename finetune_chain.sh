#!/bin/bash
# After the low-lr polish (gan05) ends: fine-tune the vocoder on stage-1 frames (gan06).
while pgrep -f "^/bin/bash ./switch_polish.sh" >/dev/null; do sleep 30; done
mkdir -p runs/gan06
cp runs/s1_01/ckpt.pt runs/gan06/stage1_used.pt     # freeze the stage 1 it trains against
python3 train_gan.py --data data/maestro16k --out runs/gan06 --init runs/gan05/ckpt.pt \
    --stage1 runs/gan06/stage1_used.pt --p-real 0.25 \
    --w-band 10 --lr 5e-5 --lr-d 5e-5 --stop-at 80000 --log-every 50 2>&1 \
    | grep --line-buffered -v "Warn\|rms_norm(" > runs/gan06/train.out &
sleep 60
./keep_ckpts.sh runs/gan06
wait
