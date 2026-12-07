r"""Type-specific loops in a set of pools (2026-12-06): would a true delta pool show delta-specific loops?

For every pool P of POOLS (DeepLoop2 coolers <POOLDIR>/<P>/<P>.deeploop2.cool, bin = anchor id - 1): call loops
(loop_caller.call_loops_clusters, BUDGET pixels), DL2 of each loop in every pool (max within +-2 anchors); P-specific
= >= 2x every other pool. Per pool: n loops, n specific, distance, strength; share of (specific) loops on a HiChIP
delta / alpha / beta / shared edge (+-1 anchor); specific loops within 100 kb of a HiChIP promoter node of a marker
gene. Also per-set DL2 at the HiChIP edges (median over the shared set, log2 vs the mean of the other pools).
Env: POOLDIR, POOLS (comma list), TAG (output suffix), GEN (hg38 -> edges_hg38 / edge_keys_atlas; hg19 -> edges_hg19 /
edge_keys), BUDGET (default 500000). Writes specific_loops_<TAG>.csv, specific_loops_<TAG>_list.csv,
specific_loops_<TAG>_edges.csv.
"""
import os
import sys

import cooler
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import loop_caller as lc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
POOLDIR, POOLS, TAG = os.environ["POOLDIR"], os.environ["POOLS"].split(","), os.environ["TAG"]
GEN = os.environ.get("GEN", "hg38")
BUDGET = int(os.environ.get("BUDGET", 500_000))
SFX = "_atlas" if GEN == "hg38" else ""
MARKERS = {"delta": "SST HHEX LEPR RBP4 BCHE GHSR CASR LY6H ERBB4 PRG4 FRZB UNC5B KCNK16 HADH PCSK1".split(),
           "alpha": "GCG ARX IRX1 IRX2 TTR LOXL4 DPP4 GC FEV PTPRT".split(),
           "beta": "INS IAPP MAFA PDX1 NKX6-1 ADCYAP1 HADH G6PC2 SLC2A2 PFKFB2 DLK1 NPTX2".split()}


def cool(p):
    return cooler.Cooler(os.path.join(POOLDIR, p, f"{p}.deeploop2.cool"))


def edge_dl2(clr, keys, cols, n):
    lo, hi = (keys >> 20) - 1, (keys & ((1 << 20) - 1)) - 1
    ch = clr.bins()[["chrom"]][:].chrom.to_numpy()[lo]
    out = np.zeros(n)
    for c in np.unique(ch):
        m = ch == c
        px = clr.pixels().fetch(c)[["bin1_id", "bin2_id", "count"]]
        k = px.bin1_id.to_numpy().astype(np.int64) * (1 << 24) + px.bin2_id.to_numpy()
        o = np.argsort(k)
        sk, sv = k[o], px["count"].to_numpy()[o]
        q = lo[m] * (1 << 24) + hi[m]
        i = np.minimum(np.searchsorted(sk, q), len(sk) - 1)
        np.maximum.at(out, cols[m], np.where(sk[i] == q, sv[i], 0.0))
    return out


def main():
    E = pd.read_csv(os.path.join(OUT, f"edges_{GEN}.tsv"), sep="\t")
    keys, cols = np.load(os.path.join(OUT, f"edge_keys{SFX}.npy")), np.load(os.path.join(OUT, f"edge_cols{SFX}.npy"))
    # HiChIP promoter nodes with gene names
    nd = pd.concat([E[["chr1", "s1", "e1", "nid1"]].set_axis(["c", "s", "e", "n"], axis=1),
                    E[["chr2", "s2", "e2", "nid2"]].set_axis(["c", "s", "e", "n"], axis=1)]).drop_duplicates("n")
    nd = nd[nd.n.str.contains("P.", regex=False)].assign(g=lambda x: x.n.str.split("P.", regex=False).str[1],
                                                          m=lambda x: (x.s + x.e) // 2)
    loops, rows = {}, []
    for p in POOLS:
        L = lc.call_loops_clusters(cool(p), BUDGET)
        loops[p] = L
        print(p, "cutoff", round(L.attrs["cutoff"], 3), "loops", len(L), flush=True)
    for p, L in loops.items():
        for q in POOLS:
            L[f"v_{q}"] = lc.values_near(cool(q), L, 2)
        others = [q for q in POOLS if q != p]
        L["fold"] = L[f"v_{p}"] / L[[f"v_{q}" for q in others]].max(1)
        L["specific"] = L.fold >= 2

    def on_edges(L, s):
        sk = np.sort(keys[np.isin(cols, np.flatnonzero((E.set == s).to_numpy()))])
        hit = np.zeros(len(L), bool)
        b1, b2 = L.bin1.to_numpy().astype(np.int64) + 1, L.bin2.to_numpy().astype(np.int64) + 1
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                q = (np.minimum(b1 + di, b2 + dj) << 20) | np.maximum(b1 + di, b2 + dj)
                i = np.minimum(np.searchsorted(sk, q), len(sk) - 1)
                hit |= sk[i] == q
        return hit

    def genes_near(L, tol=100_000):
        out = []
        for c, x1, x2 in zip(L.chrom, L.pos1, L.pos2):
            t = nd[(nd.c == c) & (((nd.m - x1).abs() <= tol) | ((nd.m - x2).abs() <= tol))]
            out.append(set(t.g))
        return out

    lists = []
    for p, L in loops.items():
        for name, m in (("all", np.ones(len(L), bool)), ("specific", L.specific.to_numpy())):
            S = L[m]
            r = {"pool": p, "loops": name, "n": int(m.sum()), "dist_kb_median": float(((S.pos2 - S.pos1) / 1e3).median()),
                 "dl2_median": float(S[f"v_{p}"].median())}
            for s in ("delta", "alpha", "beta", "shared"):
                r[f"on_hichip_{s}"] = float(on_edges(S, s).mean()) if len(S) else np.nan
            if name == "specific" and len(S):
                gs = genes_near(S)
                for t, mk in MARKERS.items():
                    hits = sorted({x for g in gs for x in g if x in mk})
                    r[f"markers_{t}"] = ",".join(hits)
                S = S.assign(genes=[",".join(sorted(g))[:80] for g in gs], pool=p)
                lists.append(S[["pool", "chrom", "pos1", "pos2", f"v_{p}", "fold", "genes"]].rename(columns={f"v_{p}": "dl2"}))
            rows.append(r)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, f"specific_loops_{TAG}.csv"), index=False)
    pd.concat(lists).sort_values(["pool", "fold"], ascending=[True, False]).to_csv(
        os.path.join(OUT, f"specific_loops_{TAG}_list.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(R.round(3).to_string(index=False), flush=True)
    # DL2 at HiChIP edge sets
    ev = {p: edge_dl2(cool(p), keys, cols, len(E)) for p in POOLS}
    er = []
    for p in POOLS:
        sh = np.median(ev[p][E.set == "shared"])
        for s in ("delta", "alpha", "beta"):
            m = (E.set == s).to_numpy()
            val = np.median(ev[p][m]) / sh
            oth = np.mean([np.median(ev[q][m]) / np.median(ev[q][E.set == "shared"]) for q in POOLS if q != p])
            er.append({"pool": p, "set": s, "dl2_median_over_shared": val, "log2_vs_others": np.log2(val / oth)})
    ER = pd.DataFrame(er)
    ER.round(4).to_csv(os.path.join(OUT, f"specific_loops_{TAG}_edges.csv"), index=False)
    print(ER.round(3).to_string(index=False), flush=True)
    for p in POOLS:
        S = loops[p][loops[p].specific]
        print(f"\n{p}-specific, top 12 by fold:")
        print(pd.concat(lists).query("pool == @p").head(12).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
