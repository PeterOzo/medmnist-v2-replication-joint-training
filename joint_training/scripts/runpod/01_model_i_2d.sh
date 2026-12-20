#!/bin/bash
# pod 1: model (i), all 12 2D datasets. Mixed schedule first (main result), then the cyclic schedule (ablation).
cd /workspace/stepc
nohup bash -c '
python jointmnist.py --model j12 --schedule mixed --rounds 100 --out /workspace/stepc_runs/j12_mixed_seed1
python jointmnist.py --model j12 --schedule cyclic --rounds 100 --out /workspace/stepc_runs/j12_cyclic_seed1
' > /workspace/stepc_runs/pod1_v2.out 2>&1 &
