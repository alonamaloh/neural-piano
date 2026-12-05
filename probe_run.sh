#!/bin/bash
# Probe a run's checkpoints at steps 32k..40k as they appear (vs the step-30k start).
#   ./probe_run.sh RUN_NAME
cd "$(dirname "$0")"
run=runs/$1
for T in 32000 34000 36000 38000 40000; do
    [ -f $run/ckpt_$T.pt ] || {
        until python3 -c "import torch,sys; sys.exit(0 if torch.load('$run/ckpt.pt',map_location='cpu',weights_only=False)['step']>=$T else 1)" 2>/dev/null; do sleep 20; done
        cp $run/ckpt.pt $run/ckpt_$T.pt
    }
    nice -n 10 python3 rl_probe.py runs/vocoder02_logbank/ckpt.pt $run/ckpt_$T.pt --batches 12 --threads 6 2>&1 \
        | grep -v -i "warn\|rms_norm" | tail -1 | sed -u "s|^|[probe $1] |"
done
