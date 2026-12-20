#!/bin/bash
# pod 3: model (iii), all 18 datasets, one set of weights used as 2D and ACS. Mixed schedule; then the untied control.
mkdir -p ~/.medmnist /workspace/stepc_runs && cp --update=none /workspace/medmnist_data/*.npz ~/.medmnist/
cd /workspace/stepc
nohup bash -c '
python jointmnist.py --model j18 --schedule mixed --rounds 100 --out /workspace/stepc_runs/j18_mixed_seed1
python jointmnist.py --model j18_untied --schedule mixed --rounds 100 --out /workspace/stepc_runs/j18untied_mixed_seed1
' > /workspace/stepc_runs/pod3_v2.out 2>&1 &
