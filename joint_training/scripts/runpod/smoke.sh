#!/bin/bash
# 2-5 minute test with the real data: downloads the datasets, trains 2 batches per dataset, evaluates, checks weight tying
cd /workspace/stepc && bash setup.sh && python jointmnist.py --model ${1:-j18} --smoke --out /workspace/stepc_runs/smoke_${1:-j18}
