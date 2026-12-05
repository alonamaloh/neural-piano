#!/bin/bash
# Long run: L2 + RL (+ KL toward the running average), from the best comparison checkpoint.
cd "$(dirname "$0")"
dir=runs/vocoder10_long
nice -n 5 python3 eval_free.py $dir --poll 300 2>&1 | grep --line-buffered -v -i warn | sed -u "s|^|[eval] |" &
python3 train.py --out $dir --data data/maestro16k --cond spec --head dual --lr 1e-4 --steps 240000 \
    --sched-start 40000 --warmup 1000 --val-every 2000 --log-every 200 --val-clips 64 \
    --l2-weight 0.1 --rl-every 4 --rl-weight 1.0 --rl-kl 1.0 --rl-kl-ref ema \
    2>&1 | grep --line-buffered -v -i "warn\|rms_norm" | sed -u "s|^|[long] |"
python3 eval_free.py $dir --once 2>&1 | grep -v -i warn | sed -u "s|^|[eval] |"
pkill -f "^python3 eval_free.py $dir --poll"
echo "== long run done"
