#!/bin/bash
# zips logs and result tables (not the weight files) for download
cd /workspace && zip -q -r stepc_results.zip stepc_runs -x "*.pt" "*.tmp" && ls -la stepc_results.zip
