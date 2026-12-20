#!/bin/bash
# shows the last lines of every run and which ones have finished
for d in /workspace/stepc_runs/*/; do echo "== $d $( [ -f $d/DONE ] && echo DONE )"; tail -n 2 $d/log.txt 2>/dev/null; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
