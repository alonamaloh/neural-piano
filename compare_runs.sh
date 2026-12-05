#!/bin/bash
# Compare gentle / +L2 / +RL continuations from the step-30k vocoder checkpoint.
# Each goes to step 40,000 with the same schedule; eval_free.py scores every checkpoint.
cd "$(dirname "$0")"
COMMON="--data data/maestro16k --cond spec --head dual --lr 1e-4 --steps 230000 --sched-start 30000
        --warmup 1000 --val-every 2000 --log-every 200 --val-clips 64 --stop-at 40000"
FILTER='warn\|rms_norm'

ckpt_step() { python3 -c "import torch; print(torch.load('$1/ckpt.pt', map_location='cpu', weights_only=False)['step'])" 2>/dev/null || echo 0; }

echo "== waiting for the gentle run to reach step 40000"
while [ "$(ckpt_step runs/vocoder04_gentle)" -lt 40000 ]; do sleep 60; done
pkill -f "^python3 train.py --data data/maestro16k --out runs/vocoder04_gentle"
sleep 20

run() {  # name, extra args
    local dir=runs/$1; shift
    mkdir -p $dir && cp runs/vocoder02_logbank/ckpt.pt $dir/
    nice -n 5 python3 eval_free.py $dir --poll 120 2>&1 | grep --line-buffered -v -i warn | sed "s|^|[eval $dir] |" &
    local ev=$!
    echo "== training $dir $*"
    python3 train.py --out $dir $COMMON "$@" 2>&1 | grep --line-buffered -v -i "$FILTER" | sed "s|^|[$dir] |"
    python3 eval_free.py $dir --once 2>&1 | grep -v -i warn | sed "s|^|[eval $dir] |"
    pkill -f "eval_free.py $dir --poll"
    wait $ev 2>/dev/null
}

run vocoder05_l2 --l2-weight 0.1
run vocoder06_rl --rl-every 4 --rl-weight 0.1
echo "== all done"
