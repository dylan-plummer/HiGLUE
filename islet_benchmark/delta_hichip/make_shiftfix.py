r"""Shift-corrected copies of the pool directories: the 35M, 70M and 98M DeepLoop2 checkpoints place their output one
anchor down-right of their input (HiCorr peak and open chromatin at (-1, -1) of the calls; 7M, 14M, 140M aligned;
offset_all.py, anchor_atac.py), so their <type>.deeploop2.cool is rewritten with both bin ids - 1 (pixels that would
leave their chromosome dropped). Everything else is a symbolic link to the source pool.
Usage: python make_shiftfix.py <source pool dir> <target dir> [pool ...]  (default: the five islet pools)"""
import os
import sys

import cooler
import numpy as np
import pandas as pd

SHIFTED = {"dl2_ld_1.0_35M_300k.pt", "dl2_ld_1.0_70M_300k.pt", "dl2_ld_1.0_98M_300k.pt",
           # re-trained 2026-11-29 (new_ckpts_20261130: input peaks at (-1, -1) of their calls, all three)
           "dl2_14M.pt", "dl2_35M.pt", "dl2_70M.pt"}
src, dst = sys.argv[1], sys.argv[2]
for t in sys.argv[3:] or ["Alpha", "Beta", "Epi_Aci", "Epi_Duc", "PSC"]:
    s, d = os.path.join(src, t), os.path.join(dst, t)
    os.makedirs(d, exist_ok=True)
    model = open(os.path.join(s, ".dl2_done")).read().split("\n")[1]
    cool = f"{t}.deeploop2.cool"
    for f in os.listdir(s):
        if f == cool and model in SHIFTED:
            continue
        if not os.path.lexists(os.path.join(d, f)):
            os.symlink(os.path.join(s, f), os.path.join(d, f))
    if model not in SHIFTED:
        print(t, model, "aligned, linked")
        continue
    clr = cooler.Cooler(os.path.join(s, cool))
    bins = clr.bins()[["chrom", "start", "end"]][:]
    chrom = bins["chrom"].to_numpy()

    def shifted():
        for c in clr.chromnames:
            px = clr.pixels().fetch(c)
            b1, b2 = px["bin1_id"].to_numpy() - 1, px["bin2_id"].to_numpy() - 1
            ok = (b1 >= 0) & (b2 >= 0)
            ok[ok] = (chrom[b1[ok]] == c) & (chrom[b2[ok]] == c)
            yield pd.DataFrame({"bin1_id": b1[ok], "bin2_id": b2[ok], "count": px["count"].to_numpy()[ok]})

    out = os.path.join(d, cool)
    if os.path.lexists(out):
        os.remove(out)
    cooler.create_cooler(out, bins, shifted(), dtypes={"count": np.float32}, ordered=True, assembly="hg19")
    print(t, model, "shifted by (-1, -1) ->", out, flush=True)
