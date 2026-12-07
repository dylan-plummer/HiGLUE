#!/usr/bin/env bash
# Depth-matched atlas Alpha_dm / Beta_dm (make_atlas_dm.py): HiCorr hg38 GATC_CATG + DeepLoop2 (dl2_ckpts_20261130,
# depth pick -> dl2_35M like atlas Delta), shift fix, then specific_loops.py on Delta (pools_dl2v2_dl2fix) + the two.
set -uo pipefail
cd /home/dmp131/HiGLUE_repo/HiGLUE
export PYTHON=/home/dmp131/anaconda3/envs/higlue/bin/python
A=/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops
O=$A/pools_depthmatch
S=${DELTA_SCR:-/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206}
HERE=$(cd "$(dirname "$0")" && pwd)
echo "[$(date -Is)] start"
DL2_CKPTS=/mnt/jinstore/JinLab04/dmp131/dl2_ckpts_20261130 DL2_CKPT_GLOB='*.pt' HICORR_ENZYME=GATC_CATG \
HICORR_REF=/mnt/jinstore/JinLab04/dmp131/hicorr_refs/hg38_GATC_CATG \
    hicorr_deeploop/scripts/run_pipeline.sh --cells $O/cells.tsv --out $O --genome hg38 --groups "Alpha_dm Beta_dm" \
    --steps "pools hicorr deeploop2 cooler" --jobs 2 || { echo "!! pipeline failed"; exit 1; }
$PYTHON "$HERE/make_shiftfix.py" $O ${O}_dl2fix Alpha_dm Beta_dm || { echo "!! shiftfix failed"; exit 1; }
[[ -e ${O}_dl2fix/Delta ]] || ln -s $A/pools_dl2v2_dl2fix/Delta ${O}_dl2fix/Delta
cd $S && POOLDIR=${O}_dl2fix POOLS=Delta,Alpha_dm,Beta_dm TAG=atlas_depthmatched GEN=hg38 \
    $PYTHON -u "$HERE/specific_loops.py" 2>&1 | grep -v Warn > specific_loops_atlas_depthmatched.log || { echo "!! specific_loops failed"; exit 1; }
echo "=== ATLAS DM DONE $(date -Is)"
