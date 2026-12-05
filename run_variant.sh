#!/bin/bash
# One comparison run from the step-30k vocoder checkpoint to step 40k, with scoring.
#   ./run_variant.sh NAME [extra train.py args...]
cd "$(dirname "$0")"
name=$1; shift
while pgrep -f "^python3 train.py --out runs/" >/dev/null; do sleep 15; done   # one run at a time
dir=runs/$name
mkdir -p $dir && cp runs/vocoder02_logbank/ckpt.pt $dir/
nice -n 5 python3 eval_free.py $dir --poll 120 2>&1 | grep --line-buffered -v -i warn | sed -u "s|^|[eval $name] |" &
echo "== training $dir $*"
python3 train.py --out $dir --data data/maestro16k --cond spec --head dual --lr 1e-4 --steps 230000 \
    --sched-start 30000 --warmup 1000 --val-every 2000 --log-every 200 --val-clips 64 --stop-at 40000 \
    "$@" 2>&1 | grep --line-buffered -v -i "warn\|rms_norm" | sed -u "s|^|[$name] |"
python3 eval_free.py $dir --once 2>&1 | grep -v -i warn | sed -u "s|^|[eval $name] |"
pkill -f "^python3 eval_free.py $dir --poll"
echo "== $name done"
