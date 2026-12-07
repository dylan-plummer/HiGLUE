r"""Distance- and width-matched control edges (2026-12-06): every delta, shared, alpha and beta edge copied K=5 times,
both nodes shifted together by a random +-2-10 Mb offset on the same chromosome (same node widths, same distance), as
sets <set>_shift. Writes edges_hg19_shift.tsv and edges_hg38_shift.tsv (original rows first, then the copies)."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
ANCH = {"hg19": "/mnt/jinstore/JinLab03/xxl1432/Reference/HiC/xww_HiCorr/references/hg19_DpnII_anchors_avg.bed",
        "hg38": "/mnt/jinstore/JinLab04/dmp131/hicorr_refs/hg38_GATC_CATG/hg38_GATC_CATG_anchors_avg.bed"}
K = 5
for g in ("hg19", "hg38"):
    rng = np.random.default_rng(1)
    E = pd.read_csv(os.path.join(OUT, f"edges_{g}.tsv"), sep="\t")
    end = pd.read_csv(ANCH[g], sep="\t", header=None, usecols=[0, 2], names=["c", "e"]).groupby("c").e.max()
    E = E[E.chr1.isin(end.index)].reset_index(drop=True) if False else E
    cp = []
    for k in range(K):
        S = E.copy()
        off = rng.uniform(2e6, 10e6, len(S)) * rng.choice([-1, 1], len(S))
        lim = end.reindex(S.chr1).to_numpy()
        lo, hi = S.s1.to_numpy(), S.e2.to_numpy()
        off = np.where(lo + off < 0, -off, off)
        off = np.where(hi + off > lim, -np.abs(off), off)
        off = off.astype(np.int64)
        for c in ("s1", "e1", "s2", "e2"):
            S[c] = S[c] + off
        S = S[(S.s1 >= 0) & (S.e2 <= lim)]
        S["set"] = S.set + "_shift"
        S["id"] = S.id.astype(str) + f"_sh{k}"
        cp.append(S)
    A = pd.concat([E] + cp, ignore_index=True)
    A.to_csv(os.path.join(OUT, f"edges_{g}_shift.tsv"), sep="\t", index=False)
    print(g, A.set.value_counts().to_dict())
