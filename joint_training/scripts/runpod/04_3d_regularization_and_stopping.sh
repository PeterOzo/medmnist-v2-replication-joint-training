#!/bin/bash
# Follow-up on the 3D model (ii): weight decay + augmentation (3 seeds), per-dataset stopping, and both together.
# (The last run was cut off at round 5 by the auto-stop watcher and was resumed by followup2.)
cd /workspace/stepc
C="--model j6 --schedule mixed --rounds 100 --umax 0 --eval_every 1"
for s in 1 2 3; do python jointmnist_v2.py $C --wd 0.05 --aug --seed $s --out /workspace/stepc_runs/j6_reg_seed$s; done
python jointmnist_v2.py $C --dstop 15 --seed 1 --out /workspace/stepc_runs/j6_dstop_seed1
python jointmnist_v2.py $C --wd 0.05 --aug --dstop 15 --seed 1 --out /workspace/stepc_runs/j6_reg_dstop_seed1
