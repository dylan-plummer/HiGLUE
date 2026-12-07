r"""Validation 2, true-delta control (2026-12-06): do the islet atlas's annotated delta cells (snm3C-seq, hg38, native
HiChIP coordinates) have more contacts at the HiChIP delta-enriched edges than atlas alpha and beta cells?

Same score as hichip_score.py: rate_X = contacts at set-X edges / contacts at shared edges; score = log2 ratio of pool
over reference. Pools: atlas Delta vs alpha + beta (weighted to delta's donor mix, half alpha half beta within donor),
vs alpha, vs beta; atlas alpha vs beta as the alpha / beta control. CI: 1,000 bootstrap resamples of the cells of both
pools. Also subsampled: random 47 / 67 delta cells (the in-house delta-call / strict pool sizes), share of 200 draws
whose delta score exceeds the 95th percentile of equally sized alpha+beta pools. Writes hichip_score_atlas.csv.
"""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
SETS = ["delta", "alpha", "beta"]


def main():
    E = pd.read_csv(os.path.join(OUT, "edges_hg38.tsv"), sep="\t")
    M = sp.load_npz(os.path.join(OUT, "cell_edge_counts_atlas.npz")).tocsc()
    cells = pd.read_csv(os.path.join(OUT, "cell_edge_counts_atlas_cells.csv"))
    X = np.column_stack([np.asarray(M[:, np.flatnonzero(E.set.to_numpy() == k)].sum(1)).ravel()
                         for k in SETS + ["shared"]] + [cells.cis_20k_2M.to_numpy()]).astype(float)
    typ = cells.cell.str.split("|").str[0].to_numpy()
    srr = cells.cell.str.split("|").str[1].to_numpy()
    donor = pd.read_csv("/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/cells.tsv", sep="\t").set_index("cell").donor
    dn = donor.reindex(srr).astype(str).to_numpy()
    rng = np.random.default_rng(0)

    def sc(wp, wr):
        p, r = wp @ X, wr @ X
        return {**{f"score_{k}": np.log2((p[i] / p[3]) / (r[i] / r[3])) for i, k in enumerate(SETS)},
                **{f"score_{k}_cis": np.log2((p[i] / p[4]) / (r[i] / r[4])) for i, k in enumerate(SETS)}}

    def ref_w(sel, types):
        r"""reference weights: sel's donor mix, equal weight per type within donor"""
        w = np.zeros(len(typ))
        for d, f in pd.Series(dn[sel]).value_counts(normalize=True).items():
            for t in types:
                m = (typ == t) & (dn == d) & ~sel
                w[m] += f / len(types) / m.sum()
        return w

    D, A, B = typ == "Delta", typ == "Alpha", typ == "Beta"
    rows = []
    for name, sel, types in (("atlas delta vs alpha+beta", D, ["Alpha", "Beta"]), ("atlas delta vs alpha", D, ["Alpha"]),
                             ("atlas delta vs beta", D, ["Beta"]), ("atlas alpha vs beta (control)", A, ["Beta"])):
        r = {"group": name, "n": int(sel.sum()), **sc(sel.astype(float), ref_w(sel, types))}
        boot = []
        refm = ref_w(sel, types) > 0
        for _ in range(1000):
            wp = np.bincount(rng.choice(np.flatnonzero(sel), sel.sum()), minlength=len(typ)).astype(float)
            ridx = np.flatnonzero(refm)
            wr0 = ref_w(sel, types)
            wr = np.zeros(len(typ))
            pick = rng.choice(ridx, len(ridx), p=wr0[ridx] / wr0[ridx].sum())
            np.add.at(wr, pick, 1.0)
            boot.append(sc(wp, wr))
        boot = pd.DataFrame(boot)
        for k in boot:
            r[f"{k}_lo"], r[f"{k}_hi"] = np.quantile(boot[k], [0.025, 0.975])
        rows.append(r)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if "cis" not in k}, flush=True)
    # power at in-house pool sizes: delta subsamples vs alpha+beta subsamples of the same size
    for n in (47, 67, 294):
        if n > D.sum():
            continue
        ds, ns = [], []
        for _ in range(200):
            m = np.zeros(len(typ), bool)
            m[rng.choice(np.flatnonzero(D), n, replace=False)] = True
            ds.append(sc(m.astype(float), ref_w(m, ["Alpha", "Beta"]))["score_delta"])
            m = np.zeros(len(typ), bool)
            m[rng.choice(np.flatnonzero(A | B), n, replace=False)] = True
            ns.append(sc(m.astype(float), ref_w(m, ["Alpha", "Beta"]))["score_delta"])
        thr = np.quantile(ns, 0.95)
        rows.append({"group": f"power: {n} atlas delta cells", "n": n, "score_delta": float(np.mean(ds)),
                     "power_vs_ab_p95": float((np.array(ds) > thr).mean()), "null_p95": float(thr)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "hichip_score_atlas.csv"), index=False)


if __name__ == "__main__":
    main()
