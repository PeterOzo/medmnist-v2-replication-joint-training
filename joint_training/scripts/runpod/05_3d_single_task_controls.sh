#!/bin/bash
# (1) finish the run that was cut off, (2) single-task controls with this code, with and without the regularisation (seed 1).
mkdir -p ~/.medmnist && cp --update=none /workspace/medmnist_data/*.npz ~/.medmnist/
cd /workspace/stepc && bash setup.sh
C="--model j6 --schedule mixed --rounds 100 --umax 0 --eval_every 1"
python jointmnist_v2.py $C --wd 0.05 --aug --dstop 15 --seed 1 --out /workspace/stepc_runs/j6_reg_dstop_seed1
for f in organmnist3d nodulemnist3d adrenalmnist3d fracturemnist3d vesselmnist3d synapsemnist3d; do
  python jointmnist_v2.py $C --only $f --wd 0.05 --aug --seed 1 --out /workspace/stepc_runs/single_reg_${f}_seed1
done
for f in organmnist3d nodulemnist3d adrenalmnist3d fracturemnist3d vesselmnist3d synapsemnist3d; do
  python jointmnist_v2.py $C --only $f --seed 1 --out /workspace/stepc_runs/single_plain_${f}_seed1
done
runpodctl stop pod $RUNPOD_POD_ID
