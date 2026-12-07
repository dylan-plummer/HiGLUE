r"""Do the atlas type-specific loops replicate in the in-house pools? (2026-12-07)

Loops: type_loops_specific.csv (atlas Delta / Alpha_dm / Beta_dm specific: DL2 >= 2x, raw reads favour the type, BH
q < 0.1) and, as background, 2,000 random loops of each atlas pool (type_loops.py rule without specificity; seed 0).
Anchors lifted hg38 -> hg19, snapped to the in-house anchors; DL2 (max within +-2 anchors) in Delta_cand, Alpha_m,
Beta_m and Ref_cand. Replication = log2 of the matching in-house pool (delta -> Delta_cand, alpha -> Alpha_m,
beta -> Beta_m) over the max of the other two of these three; for delta also over Ref_cand.
Writes replicate_loops.csv (per loop) and prints the medians and Mann-Whitney tests vs the background loops.
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
sys.path.insert(0, HERE)
import delta_loops as dl  # noqa: E402
import loop_caller as lc  # noqa: E402

OWN = {"Delta": "Delta_cand", "Alpha_dm": "Alpha_m", "Beta_dm": "Beta_m"}


def lift(L, tag):
    bed = os.path.join(OUT, f"rep_{tag}_hg38.bed")
    pd.DataFrame([(c, x, x + 1, f"{i}_{k}") for i, (c, a, b) in enumerate(zip(L.chrom, L.pos1, L.pos2))
                  for k, x in ((1, a), (2, b))]).to_csv(bed, sep="\t", header=False, index=False)
    o = bed.replace("hg38", "hg19")
    subprocess.run([dl.LO + "liftOver", bed, dl.LO + "hg38ToHg19.over.chain.gz", o, o + ".unmapped"], check=True,
                   capture_output=True)
    lf = pd.read_csv(o, sep="\t", header=None, names=["c", "s", "e", "n"]).set_index("n")
    H = pd.DataFrame({"i": np.arange(len(L)), "chrom": L.chrom.to_numpy()})
    for k in (1, 2):
        H[f"c{k}"] = [lf.c.get(f"{i}_{k}") for i in H.i]
        H[f"pos{k}"] = [lf.s.get(f"{i}_{k}", np.nan) for i in H.i]
    H = H[(H.c1 == H.chrom) & (H.c2 == H.chrom)].dropna(subset=["pos1", "pos2"]).copy()
    H[["pos1", "pos2"]] = np.sort(H[["pos1", "pos2"]].to_numpy().astype(int), axis=1)
    return H.reset_index(drop=True)


def summary(R):
    tri = ["Delta_cand", "Alpha_m", "Beta_m"]
    eps = 0.05
    R["rep"] = [np.log2((r[f"ih_{OWN[r.pool]}"] + eps) / (max(r[f"ih_{q}"] for q in tri if q != OWN[r.pool]) + eps))
                for _, r in R.iterrows()]
    R["rep_vs_ref"] = np.log2((R.ih_Delta_cand + eps) / (R.ih_Ref_cand + eps))
    for P in OWN:
        s, b = R[(R.pool == P) & (R.kind == "specific")], R[(R.pool == P) & (R.kind == "background")]
        line = (f"{P}: specific n={len(s)} median rep {s.rep.median():+.3f} (>0: {(s.rep > 0).mean():.2f}) vs background "
                f"{b.rep.median():+.3f} (>0: {(b.rep > 0).mean():.2f}); MWU p={mannwhitneyu(s.rep, b.rep, alternative='greater').pvalue:.2g}")
        if P == "Delta":
            line += (f"; vs Ref_cand median {s.rep_vs_ref.median():+.3f} (bg {b.rep_vs_ref.median():+.3f}), "
                     f"p={mannwhitneyu(s.rep_vs_ref, b.rep_vs_ref, alternative='greater').pvalue:.2g}")
        print(line, flush=True)
    return R


def main():
    S = pd.read_csv(os.path.join(OUT, "type_loops_specific.csv"))
    for P in OWN:  # type_loops.py stored the pool's own reads as reads_own
        m = S.pool == P
        S.loc[m, f"reads_{P}"] = S.loc[m, "reads_own"]
    rng = np.random.default_rng(0)
    bg = []
    for P in OWN:
        L = lc.call_loops_clusters(dl.dl2(dl.ATLAS[P], P), 500_000)
        bg.append(L.iloc[rng.choice(len(L), 2000, replace=False)].assign(pool=P))
    A = pd.concat([S.assign(kind="specific"), pd.concat(bg).assign(kind="background")], ignore_index=True)
    H = lift(A, "all")
    bins = dl.dl2(dl.INH["Delta_cand"], "Delta_cand").bins()[["chrom", "start", "end"]][:]
    H = lc.snap(H, bins)
    depth = {p: dl.cis_reads(dl.hc(d, p)) for p, d in {**dl.ATLAS, **dl.INH}.items()}
    for p, d in dl.INH.items():
        H[f"ih_{p}"] = lc.values_near(dl.dl2(d, p), H, 2)
        H[f"ihraw_{p}"] = dl.reads_near(dl.hc(d, p), H) / depth[p] * 10
    keep = ["pool", "kind", "chrom", "pos1", "pos2"] + [c for c in A.columns if c.startswith(("dl2_", "reads_"))]
    keep = [c for c in dict.fromkeys(keep) if c in A.columns]
    R = A.iloc[H.i.to_numpy()].reset_index(drop=True)[keep].join(
        H[["pos1", "pos2"] + [c for c in H.columns if c.startswith("ih")]].rename(
            columns={"pos1": "pos1_hg19", "pos2": "pos2_hg19"}))
    for p in dl.ATLAS:
        if f"reads_{p}" in R:
            R[f"raw_{p}"] = R[f"reads_{p}"] / depth[p] * 10
    tri = ["Delta_cand", "Alpha_m", "Beta_m"]
    eps = 0.05
    R["rep"] = [np.log2((r[f"ih_{OWN[r.pool]}"] + eps) / (max(r[f"ih_{q}"] for q in tri if q != OWN[r.pool]) + eps))
                for _, r in R.iterrows()]
    R["rep_vs_ref"] = np.log2((R.ih_Delta_cand + eps) / (R.ih_Ref_cand + eps))
    R.to_csv(os.path.join(OUT, "replicate_loops.csv"), index=False)
    for P in OWN:
        s, b = R[(R.pool == P) & (R.kind == "specific")], R[(R.pool == P) & (R.kind == "background")]
        line = (f"{P}: specific n={len(s)} median rep {s.rep.median():+.3f} (>0: {(s.rep > 0).mean():.2f}) vs background "
                f"{b.rep.median():+.3f} (>0: {(b.rep > 0).mean():.2f}); MWU p={mannwhitneyu(s.rep, b.rep, alternative='greater').pvalue:.2g}")
        if P == "Delta":
            line += (f"; vs Ref_cand median {s.rep_vs_ref.median():+.3f} (bg {b.rep_vs_ref.median():+.3f}), "
                     f"p={mannwhitneyu(s.rep_vs_ref, b.rep_vs_ref, alternative='greater').pvalue:.2g}")
        print(line, flush=True)


if __name__ == "__main__":
    main()
