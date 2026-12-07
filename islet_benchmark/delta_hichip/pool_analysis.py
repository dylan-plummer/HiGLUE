r"""Pseudobulk analysis of the in-house delta-candidate pool and its matched controls (2026-12-06).

Pools (make_pools.py; HiCorr + DeepLoop2 on the fixed checkpoints, shift-corrected ${P}_dl2fix): Delta_cand (294),
Ref_cand (non-candidates, same donor x call mix and depth), Alpha_m, Beta_m (final-ID alpha / beta, same donors and
depth).
  1. HiChIP edges (edges_hg19.tsv): per pool and edge, DeepLoop2 max and HiCorr observed count over the edge's anchor
     pairs; per set, the median DL2 over the shared set's median, and the share of edges above the pool's loop cutoff
     (its 500,000th strongest band pixel). -> pool_hichip.csv
  2. Loops: call_loops_clusters (500k pixels, every pool the same budget: matched depth); a Delta_cand loop is
     candidate-specific when its DL2 (max within +-2 anchors) is >= 2x that of each other pool. Share of loops /
     specific loops on a HiChIP delta, alpha, beta edge (both anchors within an edge's nodes +-1 anchor), and on an
     atlas Delta / Alpha / Beta loop (lifted, +-25 kb). -> pool_loops.csv, loops_<pool>.csv
  3. Loci: SST, HHEX, LEPR (delta), GCG (alpha), INS, IAPP (beta): log2(DL2 / pool cutoff), one scale per locus (white
     at the pooled p90, darkest p99.5), full squares, HiChIP delta edges circled. -> pool_loci.png/pdf
"""
import os
import sys

import cooler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import loop_caller as lc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
P = "/mnt/jinstore/JinLab04/dmp131/scHi-C/islet/pseudobulk_delta_dl2fix"
ATLAS = "/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/compare_inhouse_dl2v2"
POOLS = ["Delta_cand", "Ref_cand", "Alpha_m", "Beta_m"]
LABEL = {"Delta_cand": "δ candidates", "Ref_cand": "matched non-cand.", "Alpha_m": "α (matched)", "Beta_m": "β (matched)"}
SETS = ["delta", "alpha", "beta", "shared"]
LOCI = {"SST": ("chr3", 187386693, 187388187, "δ"), "HHEX": ("chr10", 94447944, 94455403, "δ"),
        "LEPR": ("chr1", 65886247, 66107242, "δ"), "GCG": ("chr2", 162999391, 163008914, "α"),
        "INS": ("chr11", 2181008, 2182571, "β"), "IAPP": ("chr12", 21507892, 21532912, "β")}
FLANK = 400_000


def cool(p, kind):
    return cooler.Cooler(os.path.join(P, p, f"{p}.{kind}.cool"))


def edge_values(clr, keys, cols, n_edges, field="count", agg=np.maximum):
    r"""per edge: max (DL2) or sum (counts) of the pool's pixels over the edge's anchor pairs (anchor id = bin + 1)"""
    lo, hi = (keys >> 20) - 1, (keys & ((1 << 20) - 1)) - 1
    bins = clr.bins()[["chrom"]][:]
    ch = bins.chrom.to_numpy()[lo]
    out = np.zeros(n_edges)
    for c in np.unique(ch):
        m = ch == c
        px = clr.pixels().fetch(c)[["bin1_id", "bin2_id", field]]
        k = px.bin1_id.to_numpy().astype(np.int64) * (1 << 24) + px.bin2_id.to_numpy()
        o = np.argsort(k)
        sk, sv = k[o], px[field].to_numpy()[o]
        q = lo[m] * (1 << 24) + hi[m]
        i = np.searchsorted(sk, q)
        i[i >= len(sk)] = 0
        v = np.where(sk[i] == q, sv[i], 0.0)
        if agg is np.maximum:
            np.maximum.at(out, cols[m], v)
        else:
            np.add.at(out, cols[m], v)
    return out


def main():
    E = pd.read_csv(os.path.join(OUT, "edges_hg19.tsv"), sep="\t")
    keys, cols = np.load(os.path.join(OUT, "edge_keys.npy")), np.load(os.path.join(OUT, "edge_cols.npy"))
    rows, loops, cut = [], {}, {}
    for p in POOLS:
        dl, hc = cool(p, "deeploop2"), cool(p, "hicorr")
        L = lc.call_loops_clusters(dl, 500_000)
        cut[p] = L.attrs["cutoff"]
        loops[p] = L
        ev = edge_values(dl, keys, cols, len(E))
        eh = edge_values(hc, keys, cols, len(E), agg=np.add)
        E[f"dl2_{p}"], E[f"obs_{p}"] = ev, eh
        med_sh = np.median(ev[E.set == "shared"])
        obs_sh = eh[E.set == "shared"].sum()
        for s in SETS:
            m = (E.set == s).to_numpy()
            rows.append({"pool": p, "set": s, "edges": int(m.sum()), "dl2_median": float(np.median(ev[m])),
                         "dl2_median_over_shared": float(np.median(ev[m]) / med_sh),
                         "share_above_cutoff": float((ev[m] >= cut[p]).mean()),
                         "obs_per_edge_over_shared": float(eh[m].sum() / m.sum() / (obs_sh / (E.set == "shared").sum()))})
        print(p, "cutoff", round(cut[p], 4), "loops", len(L), flush=True)
    H = pd.DataFrame(rows)
    for s in SETS:  # relative to the matched reference
        for c in ("dl2_median_over_shared", "obs_per_edge_over_shared", "share_above_cutoff"):
            ref = H.loc[(H.pool == "Ref_cand") & (H.set == s), c].iloc[0]
            H.loc[H.set == s, f"log2_{c}_vs_ref"] = np.log2(H.loc[H.set == s, c] / ref)
    H.round(5).to_csv(os.path.join(OUT, "pool_hichip.csv"), index=False)
    print(H.round(3).to_string(index=False), flush=True)
    E.to_csv(os.path.join(OUT, "edges_pool_values.tsv.gz"), sep="\t", index=False)

    # loops: specificity and overlap
    for p, L in loops.items():
        for q in POOLS:
            L[f"v_{q}"] = lc.values_near(cool(q, "deeploop2"), L, 2)
        L.to_csv(os.path.join(OUT, f"loops_{p}.csv"), index=False)
    D = loops["Delta_cand"]
    D["specific"] = np.all([D["v_Delta_cand"] >= 2 * D[f"v_{q}"] for q in POOLS[1:]], axis=0)
    anc = pd.read_csv(os.environ.get("ANCH", "/mnt/jinstore/JinLab03/xxl1432/Reference/HiC/xww_HiCorr/references/"
                                             "hg19_DpnII_anchors_avg.bed"), sep="\t", header=None,
                      usecols=[0, 1, 2], names=["c", "s", "e"])

    def on_edges(L, s):
        r"""loop (bin1, bin2) within +-1 anchor of an anchor pair of a set-s edge"""
        sk = np.sort(keys[np.isin(cols, np.flatnonzero((E.set == s).to_numpy()))])
        hit = np.zeros(len(L), bool)
        b1, b2 = L.bin1.to_numpy().astype(np.int64) + 1, L.bin2.to_numpy().astype(np.int64) + 1
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                q = ((np.minimum(b1 + di, b2 + dj)) << 20) | np.maximum(b1 + di, b2 + dj)
                i = np.searchsorted(sk, q)
                i[i >= len(sk)] = 0
                hit |= sk[i] == q
        return hit

    def on_atlas(L, t, tol=25_000):
        a = pd.read_csv(os.path.join(ATLAS, f"{t}.loops.hg19.csv"))
        c1, p1, p2 = [x for x in a.columns if "chrom" in x][0], *[x for x in a.columns if x.startswith("pos")][:2]
        hit = np.zeros(len(L), bool)
        for c, idx in L.groupby("chrom").indices.items():
            s = a[a[c1] == c]
            if s.empty:
                continue
            x1, x2 = s[p1].to_numpy(), s[p2].to_numpy()
            for j in idx:
                hit[j] = bool(np.any((np.abs(x1 - L.pos1.iat[j]) <= tol) & (np.abs(x2 - L.pos2.iat[j]) <= tol)))
        return hit

    rows = []
    for p, L in loops.items():
        sel = {"all": np.ones(len(L), bool)}
        if p == "Delta_cand":
            sel["candidate-specific"] = L["specific"].to_numpy()
        for name, m in sel.items():
            r = {"pool": p, "loops": name, "n": int(m.sum())}
            for s in ("delta", "alpha", "beta", "shared"):
                r[f"on_hichip_{s}"] = float(on_edges(L[m], s).mean()) if m.any() else np.nan
            for t in ("Delta", "Alpha", "Beta"):
                try:
                    r[f"on_atlas_{t}"] = float(on_atlas(L[m].reset_index(drop=True), t).mean()) if m.any() else np.nan
                except Exception as e:  # noqa: BLE001
                    r[f"on_atlas_{t}"] = np.nan
                    print("atlas", t, e)
            rows.append(r)
    LL = pd.DataFrame(rows)
    LL.round(4).to_csv(os.path.join(OUT, "pool_loops.csv"), index=False)
    print(LL.round(3).to_string(index=False), flush=True)

    # loci
    fig, axs = plt.subplots(len(LOCI), len(POOLS), figsize=(7.2, 1.85 * len(LOCI)))
    for i, (g, (c, s, e, t)) in enumerate(LOCI.items()):
        reg = (c, max(0, s - FLANK), e + FLANK)
        mats = {p: np.log2(np.maximum(cool(p, "deeploop2").matrix(balance=False).fetch(reg), 1e-6) / cut[p])
                for p in POOLS}
        allv = np.concatenate([m[np.isfinite(m)].ravel() for m in mats.values()])
        lo, hi = np.quantile(allv, 0.90), np.quantile(allv, 0.995)
        b = cool(POOLS[0], "deeploop2").bins().fetch(reg)
        bmid = ((b.start + b.end) // 2).to_numpy()
        ed = E[(E.set == "delta") & (E.chr1 == c) & (E.s1 >= reg[1]) & (E.e2 <= reg[2])]
        for j, p in enumerate(POOLS):
            ax = axs[i, j]
            ax.imshow(mats[p], cmap="Reds", vmin=lo, vmax=hi, interpolation="none")
            for r in ed.itertuples():
                x = np.searchsorted(bmid, (r.s2 + r.e2) / 2)
                y = np.searchsorted(bmid, (r.s1 + r.e1) / 2)
                ax.scatter([x], [y], s=28, facecolors="none", edgecolors="#1baf7a", lw=0.7)
            gx = np.searchsorted(bmid, (s + e) / 2)
            ax.plot([gx], [-1.5], marker="v", ms=3, c="k", clip_on=False)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(LABEL[p], fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{g} ({t})\n{c}:{reg[1] / 1e6:.2f}-{reg[2] / 1e6:.2f} Mb", fontsize=6)
    fig.suptitle("DeepLoop2, log2(value / pool cutoff); one scale per locus (p90-p99.5); green circles: HiChIP δ edges",
                 fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pool_loci.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "pool_loci.pdf"))


if __name__ == "__main__":
    main()
