#!/bin/bash
# Retune the two-branch noise network (calibrated room) on the dry oscillators + learned hall tail (s1_osc_05).
# Resumes from runs/res2_03/ckpt.pt if present. Checkpoint copies every 500 steps: pick by the separation test.
cd /home/alvaro/claude/piano
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 train_resid2.py --stage1 runs/s1_osc_05/ckpt.pt \
    --init runs/res2_02/ckpt_4000_cal2.pt --init-judges runs/res2_02/ckpt_4000.pt --out runs/res2_03 \
    --steps 3000 --batch 4 --lr 1e-4 --val-every 500 --keep-every 500 \
    2>&1 | grep --line-buffered -v "Warn\|warn\|rms_norm(" >> runs/res2_03/train.out
echo "res2_03 done"
