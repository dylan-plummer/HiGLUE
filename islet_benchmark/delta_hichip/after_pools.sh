#!/usr/bin/env bash
# waits for run_pools.sh, then runs pool_analysis.py
HERE=$(cd "$(dirname "$0")" && pwd)
cd "${DELTA_SCR:-/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206}"
until grep -qE "DELTA POOLS DONE|!! " run_pools.log; do sleep 60; done
grep -q "DELTA POOLS DONE" run_pools.log || { echo "!! pools failed, analysis not run"; exit 1; }
/home/dmp131/anaconda3/envs/higlue/bin/python -u "$HERE/pool_analysis.py" && echo "=== POOL ANALYSIS DONE $(date -Is)"
