#!/bin/bash
# run once per pod: installs what the script needs
mkdir -p /workspace/stepc_runs
pip install -q medmnist scikit-learn 2>&1 | tail -1
python -c "import torch, medmnist; print('torch', torch.__version__, '| medmnist', medmnist.__version__, '| GPU', torch.cuda.get_device_name(0))"
