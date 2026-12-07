#!/usr/bin/env bash
# HiCorr + DeepLoop2 (fixed 14M/35M/70M/140M checkpoints, shift-corrected copies in ${P}_dl2fix) of the delta pools
set -uo pipefail
cd /home/dmp131/HiGLUE_repo/HiGLUE
export PYTHON=/home/dmp131/anaconda3/envs/higlue/bin/python
P=/mnt/jinstore/JinLab04/dmp131/scHi-C/islet/pseudobulk_delta
K=/mnt/jinstore/JinLab04/dmp131/dl2_ckpts_20261130
POOLS=(Delta_cand Ref_cand Alpha_m Beta_m)
echo "[$(date -Is)] hicorr start"
env SKIP_POOLS=1 HICORR_ONLY=1 JOBS=4 OUT=$P islet_benchmark/hicorr_deeploop2.sh "${POOLS[@]}" || { echo "!! hicorr failed"; exit 1; }
echo "[$(date -Is)] dl2 start"
env CKPTS=$K CKPT_GLOB='*.pt' SHIFTFIX=1 OUT=$P islet_benchmark/loop_redo_dl2.sh "${POOLS[@]}" || { echo "!! dl2 failed"; exit 1; }
echo "=== DELTA POOLS DONE $(date -Is)"
