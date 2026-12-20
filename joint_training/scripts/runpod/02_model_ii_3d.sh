#!/bin/bash
# pod 2: model (ii), all 6 3D datasets. Mixed schedule, three seeds; the ACS control; the cyclic schedule (ablation).
mkdir -p ~/.medmnist /workspace/stepc_runs && cp -n /workspace/medmnist_data/*.npz ~/.medmnist/
cd /workspace/stepc
nohup bash -c '
for s in 1 2 3; do python jointmnist.py --model j6 --schedule mixed --rounds 100 --umax 0 --eval_every 1 --seed $s --out /workspace/stepc_runs/j6_mixed_seed$s; done
python jointmnist.py --model j6_acs --schedule mixed --rounds 100 --umax 0 --eval_every 1 --seed 1 --out /workspace/stepc_runs/j6acs_mixed_seed1
python jointmnist.py --model j6 --schedule cyclic --rounds 100 --umax 0 --eval_every 1 --seed 1 --out /workspace/stepc_runs/j6_cyclic_seed1
' > /workspace/stepc_runs/pod2_v2.out 2>&1 &
