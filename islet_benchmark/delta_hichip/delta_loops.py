r"""Delta-specific loops we can actually find (2026-12-07): atlas Delta vs depth-matched Alpha_dm / Beta_dm, then the
same loops in the in-house pools (Delta_cand, Alpha_m, Beta_m, Ref_cand; hg19).

Atlas (hg38, all three pools ~42.3 M cis reads 20 kb-2 Mb, same DeepLoop2 checkpoint): loops called in Delta
(loop_caller.call_loops_clusters, 500k pixels); per loop DL2 max within +-2 anchors in each pool and raw read pairs
(HiCorr 'count', 3 x 3 anchor pairs) in each pool. Delta-specific = DL2 >= 2x both others AND raw reads favour Delta
(one-sided binomial of Delta reads among Delta+Alpha+Beta, p0 by depth; BH over all Delta loops). Annotated with RNA
delta markers (both references, islet_atlas_loops/delta_gamma/markers.csv, plus a literature list) within 25 kb of an
anchor, protein-coding TSS within 25 kb, and whether the loop sits on a HiChIP delta / alpha / beta / shared edge.

In-house: loop anchors lifted hg38 -> hg19 (liftOver, anchor mid +-1 bp), snapped to the in-house anchor grid; DL2
(+-2 anchors) and raw reads (3 x 3) per pool, reads per 10 M cis reads. Writes delta_loops_atlas.csv (all Delta loops),
delta_loops_inhouse.csv (the shortlisted loops), log delta_loops.log.
"""
import os
import subprocess
import sys

import cooler
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import loop_caller as lc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
AT = "/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops"
IH = "/mnt/jinstore/JinLab04/dmp131/scHi-C/islet/pseudobulk_delta_dl2fix"
ATLAS = {"Delta": f"{AT}/pools_dl2v2_dl2fix/Delta", "Alpha_dm": f"{AT}/pools_depthmatch_dl2fix/Alpha_dm",
         "Beta_dm": f"{AT}/pools_depthmatch_dl2fix/Beta_dm"}
INH = {p: f"{IH}/{p}" for p in ("Delta_cand", "Alpha_m", "Beta_m", "Ref_cand")}
LO = "/mnt/jinstore/Archive01/kxt439/DeepLoop2.0/liftover/"
GTF38 = "/home/dmp131/HiGLUE_repo/HiGLUE/datasets/_shared/genomes/hg38.gtf"
LIT = "SST HHEX LEPR RBP4 BCHE GHSR CASR LY6H ERBB4 PRG4 FRZB UNC5B KCNK16 PCSK1".split()
TOL = 25_000


def dl2(d, p):
    return cooler.Cooler(f"{d}/{p}.deeploop2.cool")


def hc(d, p):
    return cooler.Cooler(f"{d}/{p}.hicorr.cool")


def reads_near(clr, L, w=1):
    r"""sum of raw read pairs in the (2w+1)^2 anchor pairs around each loop"""
    out = np.zeros(len(L))
    pos = np.arange(len(L))
    for c, idx in L.groupby("chrom").indices.items():
        px = clr.pixels().fetch(c)[["bin1_id", "bin2_id", "count"]]
        k = px.bin1_id.to_numpy().astype(np.int64) * (1 << 24) + px.bin2_id.to_numpy()
        o = np.argsort(k)
        sk, sv = k[o], px["count"].to_numpy()[o]
        b1, b2 = L.bin1.to_numpy()[idx].astype(np.int64), L.bin2.to_numpy()[idx].astype(np.int64)
        s = np.zeros(len(idx))
        for di in range(-w, w + 1):
            for dj in range(-w, w + 1):
                a, b = np.minimum(b1 + di, b2 + dj), np.maximum(b1 + di, b2 + dj)
                q = a * (1 << 24) + b
                i = np.minimum(np.searchsorted(sk, q), len(sk) - 1)
                s += np.where(sk[i] == q, sv[i], 0.0)
        out[pos[idx]] = s
    return out


def cis_reads(clr):
    r"""raw cis read pairs 20 kb - 2 Mb (millions)"""
    tot = 0.0
    bins = clr.bins()[["chrom", "start", "end"]][:]
    mid = ((bins.start + bins.end) // 2).to_numpy()
    for c in clr.chromnames:
        px = clr.pixels().fetch(c)[["bin1_id", "bin2_id", "count"]]
        d = np.abs(mid[px.bin2_id.to_numpy()] - mid[px.bin1_id.to_numpy()])
        tot += px["count"].to_numpy()[(d >= 20_000) & (d <= 2_000_000)].sum()
    return tot / 1e6


def tss38():
    g = pd.read_csv(GTF38, sep="\t", comment="#", header=None, usecols=[0, 2, 3, 4, 6, 8],
                    names=["c", "f", "s", "e", "st", "a"])
    g = g[(g.f == "gene") & g.a.str.contains('gene_type "protein_coding"|gene_biotype "protein_coding"')]
    g = g.assign(g=g.a.str.extract(r'gene_name "([^"]+)"')[0], t=np.where(g.st == "+", g.s, g.e))
    return g[["c", "t", "g"]].dropna()


def genes_at(L, T, names=None):
    out = []
    for c, x1, x2 in zip(L.chrom, L.pos1, L.pos2):
        t = T[(T.c == c) & (((T.t - x1).abs() <= TOL) | ((T.t - x2).abs() <= TOL))]
        gs = sorted(set(t.g) if names is None else set(t.g) & names)
        out.append(",".join(gs))
    return out


def on_edges(L, E, keys, cols, s):
    sk = np.sort(keys[np.isin(cols, np.flatnonzero((E.set == s).to_numpy()))])
    hit = np.zeros(len(L), bool)
    b1, b2 = L.bin1.to_numpy().astype(np.int64) + 1, L.bin2.to_numpy().astype(np.int64) + 1
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            q = (np.minimum(b1 + di, b2 + dj) << 20) | np.maximum(b1 + di, b2 + dj)
            i = np.minimum(np.searchsorted(sk, q), len(sk) - 1)
            hit |= sk[i] == q
    return hit


def main():
    depth = {p: cis_reads(hc(d, p)) for p, d in {**ATLAS, **INH}.items()}
    print("cis reads 20k-2M (M):", {k: round(v, 2) for k, v in depth.items()}, flush=True)
    L = lc.call_loops_clusters(dl2(ATLAS["Delta"], "Delta"), 500_000)
    print("Delta loops", len(L), "cutoff", round(L.attrs["cutoff"], 3), flush=True)
    for p, d in ATLAS.items():
        L[f"dl2_{p}"] = lc.values_near(dl2(d, p), L, 2)
        L[f"reads_{p}"] = reads_near(hc(d, p), L)
    L["fold"] = L.dl2_Delta / L[["dl2_Alpha_dm", "dl2_Beta_dm"]].max(1)
    n = L[["reads_Delta", "reads_Alpha_dm", "reads_Beta_dm"]].sum(1).astype(int).to_numpy()
    p0 = depth["Delta"] / (depth["Delta"] + depth["Alpha_dm"] + depth["Beta_dm"])
    L["p_reads"] = [binomtest(int(k), int(m), p0, alternative="greater").pvalue if m else 1.0
                    for k, m in zip(L.reads_Delta.astype(int), n)]
    L["q_reads"] = multipletests(L.p_reads, method="fdr_bh")[1]
    mk = pd.read_csv(f"{AT}/delta_gamma/markers.csv").query("type == 'Delta'")
    T = tss38()
    L["delta_markers"] = genes_at(L, T, set(mk.gene) | set(LIT))
    L["genes"] = [g[:100] for g in genes_at(L, T)]
    E = pd.read_csv(os.path.join(OUT, "edges_hg38.tsv"), sep="\t")
    keys, cols = np.load(os.path.join(OUT, "edge_keys_atlas.npy")), np.load(os.path.join(OUT, "edge_cols_atlas.npy"))
    for s in ("delta", "alpha", "beta", "shared"):
        L[f"hichip_{s}"] = on_edges(L, E, keys, cols, s)
    L["specific"] = (L.fold >= 2) & (L.reads_Delta > L[["reads_Alpha_dm", "reads_Beta_dm"]].max(1))
    L.to_csv(os.path.join(OUT, "delta_loops_atlas.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 50, "display.max_rows", 200)
    show = ["chrom", "pos1", "pos2", "dl2_Delta", "fold", "reads_Delta", "reads_Alpha_dm", "reads_Beta_dm", "p_reads",
            "q_reads", "hichip_delta", "delta_markers", "genes"]
    print(f"\nDL2 >= 2x and raw reads favour Delta: {L.specific.sum()}; also q_reads < 0.1: "
          f"{(L.specific & (L.q_reads < 0.1)).sum()}; at a delta marker: {(L.specific & (L.delta_markers != '')).sum()}; "
          f"on a HiChIP delta edge: {(L.specific & L.hichip_delta).sum()}")
    print("\nAll Delta loops at a delta marker (any specificity):")
    print(L[L.delta_markers != ""].sort_values("fold", ascending=False)[show].round(3).to_string(index=False))
    print("\nSpecific loops by raw-read p:")
    print(L[L.specific].sort_values("p_reads")[show].head(30).round(4).to_string(index=False))
    # shortlist: specific and (marker or HiChIP delta edge or q < 0.1), plus every marker loop with fold >= 1.5
    S = L[(L.specific & ((L.delta_markers != "") | L.hichip_delta | (L.q_reads < 0.1)))
          | ((L.delta_markers != "") & (L.fold >= 1.5))].copy().reset_index(drop=True)
    S["loop"] = np.arange(len(S))
    # lift anchors to hg19
    bed = os.path.join(OUT, "delta_loops_anchors_hg38.bed")
    rows = [(c, x, x + 1, f"{i}_{k}") for i, (c, a, b) in enumerate(zip(S.chrom, S.pos1, S.pos2))
            for k, x in ((1, a), (2, b))]
    pd.DataFrame(rows).to_csv(bed, sep="\t", header=False, index=False)
    o19 = bed.replace("hg38", "hg19")
    subprocess.run([LO + "liftOver", bed, LO + "hg38ToHg19.over.chain.gz", o19, o19 + ".unmapped"], check=True)
    lf = pd.read_csv(o19, sep="\t", header=None, names=["c", "s", "e", "n"]).set_index("n")
    H = S[["loop", "chrom", "pos1", "pos2"]].copy()
    H["c1"] = [lf.c.get(f"{i}_1") for i in H.loop]
    H["c2"] = [lf.c.get(f"{i}_2") for i in H.loop]
    H["pos1"] = [lf.s.get(f"{i}_1", np.nan) for i in H.loop]
    H["pos2"] = [lf.s.get(f"{i}_2", np.nan) for i in H.loop]
    H = H[(H.c1 == H.chrom) & (H.c2 == H.chrom)].dropna(subset=["pos1", "pos2"]).copy()
    H[["pos1", "pos2"]] = np.sort(H[["pos1", "pos2"]].to_numpy().astype(int), axis=1)
    bins = dl2(INH["Delta_cand"], "Delta_cand").bins()[["chrom", "start", "end"]][:]
    H = lc.snap(H.reset_index(drop=True), bins)
    for p, d in INH.items():
        H[f"ih_dl2_{p}"] = lc.values_near(dl2(d, p), H, 2)
        H[f"ih_reads_{p}"] = reads_near(hc(d, p), H)
        H[f"ih_rp10M_{p}"] = H[f"ih_reads_{p}"] / depth[p] * 10
    for p in ATLAS:
        S[f"rp10M_{p}"] = S[f"reads_{p}"] / depth[p] * 10
    R = S.merge(H.drop(columns=["chrom"]).rename(columns={"pos1": "pos1_hg19", "pos2": "pos2_hg19",
                                                           "bin1": "bin1_hg19", "bin2": "bin2_hg19"}),
                on="loop", how="left")
    R["ih_fold_cand"] = R.ih_dl2_Delta_cand / R[["ih_dl2_Alpha_m", "ih_dl2_Beta_m"]].max(1)
    R["ih_fold_cand_ref"] = R.ih_dl2_Delta_cand / R.ih_dl2_Ref_cand
    R.to_csv(os.path.join(OUT, "delta_loops_inhouse.csv"), index=False)
    show2 = ["chrom", "pos1", "pos2", "fold", "reads_Delta", "reads_Alpha_dm", "reads_Beta_dm", "q_reads",
             "hichip_delta", "delta_markers", "ih_dl2_Delta_cand", "ih_dl2_Alpha_m", "ih_dl2_Beta_m", "ih_dl2_Ref_cand",
             "ih_rp10M_Delta_cand", "ih_rp10M_Alpha_m", "ih_rp10M_Beta_m", "ih_rp10M_Ref_cand", "ih_fold_cand"]
    print("\nShortlist in the in-house pools:")
    print(R.sort_values("p_reads")[show2].round(3).to_string(index=False))
    ok = R.ih_fold_cand.notna()
    print(f"\nin-house: candidates >= every comparator (DL2) at {(R.ih_fold_cand[ok] > 1).sum()} of {ok.sum()}"
          f"; >= 1.5x {(R.ih_fold_cand[ok] >= 1.5).sum()}; median fold {R.ih_fold_cand[ok].median():.2f}; "
          f"vs Ref_cand > 1 at {(R.ih_fold_cand_ref[ok] > 1).sum()}")


if __name__ == "__main__":
    main()
