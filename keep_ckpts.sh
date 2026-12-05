#!/bin/bash
# Copy every new checkpoint of a run to ckpt_<step>.pt, so a bad night can be rolled back.
run=$1; last=""
while pgrep -f "^python3 train_gan.py" >/dev/null; do
  if [ -f $run/ckpt.pt ]; then
    m=$(stat -c %Y $run/ckpt.pt)
    if [ "$m" != "$last" ]; then
      sleep 5
      s=$(python3 -c "import torch;print(torch.load('$run/ckpt.pt',map_location='cpu',weights_only=False)['step'])")
      cp $run/ckpt.pt $run/ckpt_$s.pt; last=$m
    fi
  fi
  sleep 60
done
