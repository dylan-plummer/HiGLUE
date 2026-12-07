r"""Raw-read-supported type-specific loops of the depth-matched atlas endocrine pools and the genes they reach
(2026-12-07). Same rule for Delta, Alpha_dm and Beta_dm (all ~21 M HiCorr cis reads 20 kb-2 Mb, same DL2 checkpoint):
  loops of P (call_loops_clusters, 500k pixels); DL2 max within +-2 anchors in each pool; raw read pairs (HiCorr count,
  3 x 3 anchor pairs) in each pool; P-specific = DL2 >= 2x both others, raw reads of P > both others and one-sided
  binomial of P's reads among the three (p0 by depth) BH q < 0.1.
Genes: log2 mean expression of P over max(other two endocrine types of the three) in PancDB and in-house Drop-seq
(library-normalised, pseudocount 0.01); P-enriched = >= 1 in both references and detected in >= 2% of P cells in both.
Per pool: share of specific loops vs all loops of P with a P-enriched protein-coding TSS within 50 kb of an anchor
(Fisher), and the genes. Writes type_loops.csv (per pool), type_loops_specific.csv (the loops), type_expr.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "atlas_loops"))
import delta_loops as dl  # noqa: E402
import loop_caller as lc  # noqa: E402

TOL = 50_000
TYPE = {"Delta": "Delta", "Alpha_dm": "Alpha", "Beta_dm": "Beta"}


def expr():
    path = os.path.join(OUT, "type_expr.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)
    import markers as M
    cols = {}
    for name, (p, col) in M.RNA.items():
        m, d = M.stats(p, col)
        for t in ("Delta", "Alpha", "Beta"):
            oth = [o for o in ("Delta", "Alpha", "Beta") if o != t]
            cols[f"lfc_{t}_{name}"] = np.log2((m[t] + 0.01) / (m[oth].max(1) + 0.01))
            cols[f"det_{t}_{name}"] = d[t]
    X = pd.DataFrame(cols).dropna()
    X.to_csv(path)
    return X


def main():
    X = expr()
    T = dl.tss38()
    depth = {p: dl.cis_reads(dl.hc(d, p)) for p, d in dl.ATLAS.items()}
    rows, spec = [], []
    for P, Tn in TYPE.items():
        enr = set(X.index[(X[f"lfc_{Tn}_pancdb"] >= 1) & (X[f"lfc_{Tn}_dropseq"] >= 1) &
                          (X[f"det_{Tn}_pancdb"] >= 0.02) & (X[f"det_{Tn}_dropseq"] >= 0.02)])
        L = lc.call_loops_clusters(dl.dl2(dl.ATLAS[P], P), 500_000)
        for q, d in dl.ATLAS.items():
            L[f"dl2_{q}"] = lc.values_near(dl.dl2(d, q), L, 2)
            L[f"reads_{q}"] = dl.reads_near(dl.hc(d, q), L)
        oth = [q for q in dl.ATLAS if q != P]
        L["fold"] = L[f"dl2_{P}"] / L[[f"dl2_{q}" for q in oth]].max(1)
        n = L[[f"reads_{q}" for q in dl.ATLAS]].sum(1).astype(int).to_numpy()
        p0 = depth[P] / sum(depth.values())
        L["p_reads"] = [binomtest(int(k), int(m), p0, alternative="greater").pvalue if m else 1.0
                        for k, m in zip(L[f"reads_{P}"].astype(int), n)]
        L["q_reads"] = multipletests(L.p_reads, method="fdr_bh")[1]
        L["specific"] = (L.fold >= 2) & (L[f"reads_{P}"] > L[[f"reads_{q}" for q in oth]].max(1)) & (L.q_reads < 0.1)
        dl.TOL = TOL
        L["enriched_genes"] = dl.genes_at(L, T, enr)
        hit = L.enriched_genes != ""
        s = L.specific
        a, b, c, d_ = (s & hit).sum(), (s & ~hit).sum(), (~s & hit).sum(), (~s & ~hit).sum()
        orr, pf = fisher_exact([[a, b], [c, d_]], alternative="greater")
        genes = sorted({g for x in L.loc[s & hit, "enriched_genes"] for g in x.split(",")})
        rows.append({"pool": P, "loops": len(L), "specific": int(s.sum()), "enriched_genes": len(enr),
                     "share_specific_at_enriched": a / max(s.sum(), 1), "share_all_at_enriched": hit.mean(),
                     "odds_ratio": orr, "p_fisher": pf, "genes": ",".join(genes)})
        print(rows[-1], flush=True)
        spec.append(L[s].assign(pool=P).rename(columns={f"reads_{P}": "reads_own"}))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "type_loops.csv"), index=False)
    pd.concat(spec).to_csv(os.path.join(OUT, "type_loops_specific.csv"), index=False)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
