r"""Per-cell raw contacts at the HiChIP type-enriched edges (2026-12-06; validation 2).

In-house islet scHi-C cells (the 5,543 of the benchmark), their DpnII fragment pairs (hicorr_pools.FRAG_DIRS) mapped
to HiCorr hg19 DpnII anchors (as the pseudobulk pools). An edge (edges_hg19.tsv, both HiChIP nodes lifted) covers
every anchor pair between the anchors overlapping node 1 and those overlapping node 2. Writes
  cell_edge_counts.npz  sparse cells x edges counts (rows = cells, cols = edges_hg19.tsv rows), cells, cis_20k_2M
                        (contacts between anchors 20 kb - 2 Mb apart, per cell)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = "/home/dmp131/HiGLUE_repo/HiGLUE"
sys.path.insert(0, os.path.join(REPO, "islet_benchmark"))
import hicorr_pools as hp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
ATLAS = os.environ.get("ATLAS") == "1"  # islet atlas cells (hg38 GATC_CATG anchors, edges_hg38.tsv), tag "_atlas"
TAG = ("_atlas" if ATLAS else "") + os.environ.get("TAG_EXTRA", "")  # e.g. "_shift" with EDGES_SUFFIX
HG38 = "/mnt/jinstore/JinLab04/dmp131/hicorr_refs/hg38_GATC_CATG/"
ANCH = (HG38 + "hg38_GATC_CATG_anchors_avg.bed" if ATLAS else
        "/mnt/jinstore/JinLab03/xxl1432/Reference/HiC/xww_HiCorr/references/hg19_DpnII_anchors_avg.bed")
if ATLAS:
    hp.FRAG2ANCHOR = HG38 + "hg38_GATC_CATG_frag_2_anchor"
ATLAS_POOLS = "/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/pools"
SHARE = os.path.join(REPO, "paper/figures/figS_delta_share.csv.gz")

A = pd.read_csv(ANCH, sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "a"])
A["id"] = A.a.str[2:].astype(np.int64)
MID = np.zeros(A.id.max() + 1, np.int64)
MID[A.id.to_numpy()] = ((A.s + A.e) // 2).to_numpy()
CHR = np.full(A.id.max() + 1, -1, np.int64)
CHR[A.id.to_numpy()] = pd.factorize(A.c)[0]


def node_anchors(c, s, e, by_chr):
    if c not in by_chr:
        return np.zeros(0, np.int64)
    a = by_chr[c]
    i0 = np.searchsorted(a.e.to_numpy(), s)
    i1 = np.searchsorted(a.s.to_numpy(), e, side="right")
    return a.id.to_numpy()[i0:i1]


def edge_keys():
    E = pd.read_csv(os.path.join(OUT, ("edges_hg38" if ATLAS else "edges_hg19") + os.environ.get("EDGES_SUFFIX", "") + ".tsv"), sep="\t")
    by_chr = {c: g.sort_values("s").reset_index(drop=True) for c, g in A.groupby("c")}
    keys, cols = [], []
    for j, r in enumerate(E.itertuples()):
        a1 = node_anchors(r.chr1, r.s1, r.e1, by_chr)
        a2 = node_anchors(r.chr2, r.s2, r.e2, by_chr)
        if not len(a1) or not len(a2):
            continue
        x, y = np.meshgrid(a1, a2, indexing="ij")
        lo, hi = np.minimum(x, y).ravel(), np.maximum(x, y).ravel()
        k = (lo << 20) | hi
        keys.append(k[lo != hi])
        cols.append(np.full((lo != hi).sum(), j))
    keys, cols = np.concatenate(keys), np.concatenate(cols)
    o = np.argsort(keys, kind="stable")
    return E, keys[o], cols[o]


def count_cell(arg):
    cell, path = arg
    k, n = hp._read_cell(path)
    a1, a2 = k >> 20, k & ((1 << 20) - 1)
    lo, hi = np.minimum(a1, a2), np.maximum(a1, a2)
    d = np.abs(MID[hi] - MID[lo])
    cis = int(n[(d >= 20000) & (d <= 2000000) & (CHR[lo] == CHR[hi])].sum())
    k = (lo << 20) | hi
    # every (contact, edge) match: an anchor pair can belong to several edges
    left = np.searchsorted(KEYS, k, side="left")
    right = np.searchsorted(KEYS, k, side="right")
    m = right > left
    rows_c, rows_v = [], []
    for i in np.flatnonzero(m):
        rows_c.append(COLS[left[i]:right[i]])
        rows_v.append(np.full(right[i] - left[i], n[i]))
    if rows_c:
        c, v = np.concatenate(rows_c), np.concatenate(rows_v)
        u, inv = np.unique(c, return_inverse=True)
        return cell, cis, u, np.bincount(inv, weights=v)
    return cell, cis, np.zeros(0, np.int64), np.zeros(0)


def init():
    hp._init()
    global KEYS, COLS
    KEYS, COLS = np.load(os.path.join(OUT, "edge_keys" + TAG + ".npy")), np.load(os.path.join(OUT, "edge_cols" + TAG + ".npy"))


def main():
    E, keys, cols = edge_keys()
    np.save(os.path.join(OUT, "edge_keys" + TAG + ".npy"), keys)
    np.save(os.path.join(OUT, "edge_cols" + TAG + ".npy"), cols)
    print(len(E), "edges,", len(keys), "anchor pairs", flush=True)
    jobs = []
    if ATLAS:
        for t in ("Alpha", "Beta", "Delta"):
            c = pd.read_csv(os.path.join(ATLAS_POOLS, t, "cells.tsv"), sep="\t")
            jobs += [(f"{t}|{x}", p) for x, p in zip(c.cell, c.cis)]
        cells = []
    else:
        cells = pd.read_csv(SHARE, usecols=["dataset", "cell"]).query("dataset == 'islet_full'").cell.unique()
        ref = pd.read_csv(os.path.join(REPO, hp.HIC_REF), sep="\t").drop_duplicates("cell").set_index("cell")
    for c in cells:
        b = int(ref.loc[c, "batch"])
        name = c[len(hp.PREFIX_13):] if b == 13 and c.startswith(hp.PREFIX_13) else c
        jobs.append((c, os.path.join(hp.FRAG_DIRS[b], f"frag_loop.{name}.cis.filter")))
    miss = [p for _, p in jobs if not os.path.exists(p)]
    assert not miss, (len(miss), miss[:3])
    res = []
    with Pool(24, initializer=init) as p:
        for i, r in enumerate(p.imap(count_cell, jobs, chunksize=8)):
            res.append(r)
            if i % 500 == 0:
                print(i, flush=True)
    rows = np.concatenate([np.full(len(r[2]), i) for i, r in enumerate(res)])
    M = sp.csr_matrix((np.concatenate([r[3] for r in res]), (rows, np.concatenate([r[2] for r in res]))),
                      shape=(len(res), len(E)))
    sp.save_npz(os.path.join(OUT, f"cell_edge_counts{TAG}.npz"), M)
    pd.DataFrame({"cell": [r[0] for r in res], "cis_20k_2M": [r[1] for r in res]}).to_csv(
        os.path.join(OUT, f"cell_edge_counts{TAG}_cells.csv"), index=False)
    print("done", M.shape, M.sum(), flush=True)


if __name__ == "__main__":
    main()
