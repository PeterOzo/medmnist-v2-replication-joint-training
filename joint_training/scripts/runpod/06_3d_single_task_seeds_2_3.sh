#!/bin/bash
# Seeds 2 and 3 of the regularised single-task control, so that it has three seeds like the joint model.
mkdir -p ~/.medmnist && cp --update=none /workspace/medmnist_data/*.npz ~/.medmnist/
cd /workspace/stepc && bash setup.sh
for s in 2 3; do
  for f in organmnist3d nodulemnist3d adrenalmnist3d fracturemnist3d vesselmnist3d synapsemnist3d; do
    python jointmnist_v2.py --model j6 --schedule mixed --rounds 100 --umax 0 --eval_every 1 --only $f --wd 0.05 --aug --seed $s --out /workspace/stepc_runs/single_reg_${f}_seed$s
  done
done
runpodctl stop pod $RUNPOD_POD_ID
