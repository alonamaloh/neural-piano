#!/bin/bash
# After the L2 run finishes: final score for it, then the RL comparison run.
cd "$(dirname "$0")"
while kill -0 1861003 2>/dev/null; do sleep 15; done
python3 eval_free.py runs/vocoder05_l2 --once 2>&1 | grep -v -i warn | sed -u "s|^|[eval l2] |"
kill 1861000 2>/dev/null
dir=runs/vocoder06_rl
mkdir -p $dir && cp runs/vocoder02_logbank/ckpt.pt $dir/
nice -n 5 python3 eval_free.py $dir --poll 120 2>&1 | grep --line-buffered -v -i warn | sed -u "s|^|[eval rl] |" &
echo "== training $dir"
python3 train.py --out $dir --data data/maestro16k --cond spec --head dual --lr 1e-4 --steps 230000 \
    --sched-start 30000 --warmup 1000 --val-every 2000 --log-every 200 --val-clips 64 --stop-at 40000 \
    --rl-every 4 --rl-weight 1.0 2>&1 | grep --line-buffered -v -i "warn\|rms_norm" | sed -u "s|^|[rl] |"
python3 eval_free.py $dir --once 2>&1 | grep -v -i warn | sed -u "s|^|[eval rl] |"
pkill -f "^python3 eval_free.py $dir --poll"
echo "== all done"
