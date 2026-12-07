r"""
Anchor-level pseudobulks of the in-house cell type IDs, the input of HiCorr.

``pools``: one directory per cell type (``refined_id`` of
inhouse_celltype_ids/cells_confidence.csv: Alpha, Beta, acinar, ductal and the
PSC candidates) with the list of its cells' per-cell fragment files
(``cells.tsv``) and the md5 of the sorted cell names (``cells.md5``), which the
pipeline uses to rerun a type when its cells change.

``merge``: sums the cells' fragment-pair counts per anchor pair (the HiCorr
DpnII hg19 frag -> anchor map) and writes ``end_loop.cis`` and
``end_loop.trans`` exactly like HiCorr's fragdata_to_anchordata.pl (pairs
inside one anchor dropped, rows sorted by anchor 1 then anchor 2, orientation
as in the fragment files), without holding every pair in a Perl hash.

Usage (from the repository root):
    python islet_benchmark/hicorr_pools.py pools --out <dir>   # alpha/beta: high tier + sorted (--all_tiers: all)
    python islet_benchmark/hicorr_pools.py merge --type_dir <dir>/Alpha
"""
import argparse
import hashlib
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

# since 2026-11-15: the combined IDs on islet_full (until then inhouse_celltype_ids/ on datasets/islet_inhouse)
IDS = "islet_benchmark/inhouse_celltype_ids_combined/cells_confidence.csv"
HIC_REF = "datasets/islet_full/hic_ref.tsv"
FRAG2ANCHOR = "/mnt/jinstore/JinLab03/xxl1432/Reference/HiC/xww_HiCorr/references/hg19_DpnII_frag_2_anchor"
TYPES = {"Alpha": "Alpha", "Beta": "Beta", "Epi Aci": "Epi_Aci", "Epi Duc": "Epi_Duc", "PSC": "PSC"}
# per-cell fragment directories, indexed by the ``batch`` column of hic_ref.tsv
# (same order as /mnt/jinstore/JinLab04/dmp131/scHi-C/islet/bin_from_frags.py, which built hic_ref)
FRAG_DIRS = [
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2026_6_17_new_y42/2.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2026_6_17_new_y61_42_1015/2.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2026_6_17_new_y61_42_955/2.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2026_3_17/2.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2026_3_13/4.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2025_10_08/4.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2025_8_12/4.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2025_7_26/4.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2025_9_11/4.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2025_7_8_second/5.mapping/processed_frag",
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2025_6_3/4.mapping/processed_frag",
    "/mnt/jinstore/Archive01/ssz20/scHiC/Leina_10032022/new/processed",
    "/mnt/jinstore/JinLab04/dmp131/scHi-C/islet/y19_frags/processed_frag",  # 12: y19 donor (bin_y19_full.py)
    # 13: 61y repeat. Was /home/xxl1432/HiCorr_Deeploop/.../data_2026_11_9_61y_repeat/2.mapping/processed_frag; moved
    # by xxl1432 to Archive03 (4.mapping) before 2026-11-26 (all indexed files same size, donor_manifest/frag_index.csv),
    # then renamed 4.mapping_FASTQ by 2026-12-02 (same sizes; 5.mapping_demultiplexed is a different demultiplexing)
    "/mnt/jinstore/Archive03/xxl1432/6.leina_scDip-c/data_2026_11_9_61y_repeat/4.mapping_FASTQ/processed_frag",
]
# batch 13 cells are named PREFIX_13 + their barcode; the fragment files carry the barcode only
PREFIX_13 = "hIslet_61y_repeat_"


def pools(args):
    conf = pd.read_csv(args.ids, index_col=0)
    rid = conf["refined_id"].astype(str).str.replace(" (candidate)", "", regex=False)
    if not args.all_tiers:
        # since 2026-11-24: alpha / beta pools from high-tier IDs plus FACS-sorted cells of that type; the replicated
        # tier is not supported by the sorted-cell axis (sorted_axis_label_check.py)
        srt = conf["sorted"].astype(str)
        ab = rid.isin(["Alpha", "Beta"])
        ok = (conf["confidence"] == "high") | (srt == rid)
        print(f"alpha/beta: dropping {int((ab & ~ok).sum())} replicated-tier cells")
        rid = rid.where(~ab | ok, "low confidence")
    ref = pd.read_csv(HIC_REF, sep="\t").drop_duplicates("cell").set_index("cell")
    for t, tag in TYPES.items():
        cells = sorted(rid.index[rid == t])
        d = os.path.join(args.out, tag)
        os.makedirs(d, exist_ok=True)
        rows = []
        for c in cells:
            b = int(ref.loc[c, "batch"])
            fd = FRAG_DIRS[b]
            name = c[len(PREFIX_13):] if b == 13 and c.startswith(PREFIX_13) else c
            cis, trans = (os.path.join(fd, f"frag_loop.{name}.{s}") for s in ("cis.filter", "trans"))
            for f in (cis, trans):
                if not os.path.exists(f):
                    raise FileNotFoundError(f)
            rows.append((c, cis, trans))
        pd.DataFrame(rows, columns=["cell", "cis", "trans"]).to_csv(os.path.join(d, "cells.tsv"), sep="\t", index=False)
        key = hashlib.md5("\n".join(cells).encode()).hexdigest()
        with open(os.path.join(d, "cells.md5"), "w") as f:
            f.write(key + "\n")
        print(f"{tag}: {len(cells)} cells, key {key}")


def _frag_map():
    m = pd.read_csv(FRAG2ANCHOR, sep="\t", header=None, names=["f", "a"])
    fid = m["f"].str[5:].astype(np.int64).to_numpy()
    aid = m["a"].str[2:].astype(np.int64).to_numpy()
    lut = np.zeros(fid.max() + 1, dtype=np.int64)
    lut[fid] = aid
    return lut


LUT = None


def _init():
    global LUT
    LUT = _frag_map()


def _read_cell(path):
    df = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], names=["f1", "f2", "n"], dtype=str)
    if len(df) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a1 = LUT[df["f1"].str[5:].astype(np.int64).to_numpy()]
    a2 = LUT[df["f2"].str[5:].astype(np.int64).to_numpy()]
    n = df["n"].astype(np.int64).to_numpy()
    keep = a1 != a2
    return (a1[keep] << 20) | a2[keep], n[keep]


def _aggregate(keys, counts):
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=counts).astype(np.int64)


def _thin(type_dir, kind, keys, counts):
    r"""depth-matched pools (loop_redo_pools.py, 2026-11-26): when ``<type_dir>/thin.json`` exists, keep every contact
    independently with probability p (binomial thinning of the anchor-pair counts = random subsample of the pooled
    fragment pairs). The fragment files list each contact in both orientations, so the canonical pair (a1 < a2) is
    thinned and its mirror gets the same count. No thin.json: unchanged (the paper pools)."""
    f = os.path.join(type_dir, "thin.json")
    if not os.path.exists(f):
        return keys, counts
    import json
    import zlib
    spec = json.load(open(f))
    p = float(spec["p"])
    rng = np.random.default_rng(int(spec["seed"]) + zlib.crc32(kind.encode()))
    a1, a2 = keys >> 20, keys & ((1 << 20) - 1)
    mirror = (a2 << 20) | a1
    j = np.searchsorted(keys, mirror)
    j = np.minimum(j, len(keys) - 1)
    has = keys[j] == mirror
    canon = a1 < a2
    lone = ~has  # no mirror row (not expected): thinned on its own
    out = counts.copy()
    draw = canon & has
    out[draw] = rng.binomial(counts[draw], p)
    out[j[draw]] = out[draw]
    out[lone] = rng.binomial(counts[lone], p)
    asym = int((has & canon & (counts != counts[j])).sum())
    keep = out > 0
    print(f"thin {kind}: p {p:.5f}, {int(counts.sum())} -> {int(out.sum())} contacts, {int(lone.sum())} rows without "
          f"mirror, {asym} asymmetric pairs", flush=True)
    return keys[keep], out[keep]


def merge(args):
    cells = pd.read_csv(os.path.join(args.type_dir, "cells.tsv"), sep="\t")
    assert _frag_map().max() < (1 << 20)
    with Pool(args.threads, initializer=_init) as pool:
        for kind in ("cis", "trans"):
            keys, counts = np.zeros(0, np.int64), np.zeros(0, np.int64)
            buf_k, buf_n = [], []
            for i, (k, n) in enumerate(pool.imap(_read_cell, cells[kind], chunksize=4)):
                buf_k.append(k)
                buf_n.append(n)
                if len(buf_k) == 100 or i == len(cells) - 1:
                    keys, counts = _aggregate(np.concatenate([keys] + buf_k), np.concatenate([counts] + buf_n))
                    buf_k, buf_n = [], []
            keys, counts = _thin(args.type_dir, kind, keys, counts)
            out = os.path.join(args.type_dir, f"end_loop.{kind}")
            # np.unique sorts by (a1 << 20 | a2), i.e. by anchor 1 then anchor 2 like the Perl script
            pd.DataFrame({"a1": "A_" + pd.Series(keys >> 20).astype(str),
                          "a2": "A_" + pd.Series(keys & ((1 << 20) - 1)).astype(str),
                          "n": counts}).to_csv(out, sep="\t", header=False, index=False)
            print(f"{out}: {len(keys)} anchor pairs, {counts.sum()} contacts")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pools")
    a.add_argument("--out", required=True)
    a.add_argument("--ids", default=IDS)
    a.add_argument("--all_tiers", action="store_true", help="alpha / beta pools from every tier (before 2026-11-24)")
    b = sub.add_parser("merge")
    b.add_argument("--type_dir", required=True)
    b.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    {"pools": pools, "merge": merge}[args.cmd](args)
