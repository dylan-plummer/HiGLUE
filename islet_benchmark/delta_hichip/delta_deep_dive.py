r"""Are there delta cells in the unsorted in-house islets that we cannot find? (2026-12-06, after the pseudobulk)

Counts: cell_edge_counts{_atlas}_shift.npz on edges_{hg19,hg38}_shift.tsv = HiChIP edge sets (delta, alpha, beta,
shared) + 5 distance- and node-width-matched shifted copies of each edge (<set>_shift, +-2-10 Mb). For a pool,
  enrich_X  = contacts at X / contacts at X_shift          (edge contact beyond distance; "loopiness" of set X)
  dscore_X  = log2[(enrich_X / enrich_shared)(pool) / (same)(reference)]   (set-specific, distance-controlled)
  score_X   = log2[(X / shared)(pool) / (same)(reference)]               (validation-2 score, for comparison)

1. What sets the candidate pool apart: per-cell features of Delta_cand vs Ref_cand / Alpha_m / Beta_m (pool cell lists).
2. Mixture calibration on the atlas: pools of a fraction f of atlas delta cells in alpha+beta, delta score vs f; the
   in-house candidate / strict / delta-call scores (bootstrap CIs) read as an implied delta fraction.
3. Single-cell feasibility on the atlas: per-cell delta score (cross-validated logistic regression on the per-set
   distance-normalised rates and depth) AUROC delta vs alpha+beta; precision in the top 5%.
4. HiGLUE-free search in the in-house unsorted endocrine cells: delta edges split in random halves A / B; rank cells by
   the half-A delta score, pool the top N, test the pool on half B (and the reverse) against the other unsorted
   endocrine cells weighted to the pool's donor mix; null: 200 random pools; atlas run of the same procedure as a
   positive control (delta cells planted at their true frequency).
Writes deep_dive_*.csv and prints a summary.
"""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
REPO = "/home/dmp131/HiGLUE_repo/HiGLUE"
SHARE = os.path.join(REPO, "paper/figures/figS_delta_share.csv.gz")
IDS = os.path.join(REPO, "islet_benchmark/inhouse_celltype_ids_combined/cells_confidence.csv")
POOLS = "/mnt/jinstore/JinLab04/dmp131/scHi-C/islet/pseudobulk_delta"
ENDO = ["Alpha", "Beta", "Delta", "Gamma"]
BASE = ["delta", "alpha", "beta", "shared"]
rng = np.random.default_rng(0)


def load(tag, gen):
    E = pd.read_csv(os.path.join(OUT, f"edges_{gen}_shift.tsv"), sep="\t")
    M = sp.load_npz(os.path.join(OUT, f"cell_edge_counts{tag}_shift.npz")).tocsc()
    cells = pd.read_csv(os.path.join(OUT, f"cell_edge_counts{tag}_shift_cells.csv"))
    # delta halves by original edge id (copies follow their edge)
    orig = E.id.astype(str).str.replace(r"_sh\d+$", "", regex=True)
    dids = np.sort(orig[E.set == "delta"].unique())
    half = pd.Series(np.random.default_rng(7).permutation(len(dids)) % 2, index=dids)
    cols = {}
    for s in BASE:
        for suf in ("", "_shift"):
            cols[s + suf] = np.flatnonzero((E.set == s + suf).to_numpy())
    for h in (0, 1):
        for suf in ("", "_shift"):
            m = (E.set == "delta" + suf).to_numpy() & (orig.map(half) == h).to_numpy()
            cols[f"delta{'AB'[h]}{suf}"] = np.flatnonzero(m)
    X = pd.DataFrame({k: np.asarray(M[:, v].sum(1)).ravel() for k, v in cols.items()}, index=cells.cell)
    X["cis"] = cells.cis_20k_2M.to_numpy()
    return X


def pool_scores(xp, xr, sets=("delta", "alpha", "beta")):
    r"""xp, xr: summed count vectors (pd.Series) of pool and reference"""
    out = {}
    for s in sets:
        ep, er = xp[s] / xp[s + "_shift"], xr[s] / xr[s + "_shift"]
        sp_, sr = xp["shared"] / xp["shared_shift"], xr["shared"] / xr["shared_shift"]
        out[f"dscore_{s}"] = np.log2((ep / sp_) / (er / sr))
        out[f"score_{s}"] = np.log2((xp[s] / xp["shared"]) / (xr[s] / xr["shared"]))
        out[f"enrich_{s}_vs_ref"] = np.log2(ep / er)
    out["enrich_shared_vs_ref"] = np.log2((xp["shared"] / xp["shared_shift"]) / (xr["shared"] / xr["shared_shift"]))
    return out


def main():
    XA = load("_atlas", "hg38")
    XI = load("", "hg19")
    typ = XA.index.str.split("|").str[0].to_numpy()
    srr = XA.index.str.split("|").str[1].to_numpy()
    adon = pd.read_csv("/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/cells.tsv", sep="\t").set_index("cell").donor
    adon = adon.reindex(srr).astype(str).to_numpy()

    # ---------- in-house metadata
    s = pd.read_csv(SHARE).query("dataset == 'islet_full'")
    s = s.assign(hit=(s.delta_share >= 0.15) & s.call.isin(ENDO), any_=s.delta_share >= 0.15, dc=s.call == "Delta")
    g = s.groupby("cell").agg(n_pass=("hit", "sum"), n_any=("any_", "sum"), n_dc=("dc", "sum"),
                              truth=("truth", "first"), donor=("donor", "first"),
                              call=("call", lambda x: x.mode().iloc[0])).reindex(XI.index)
    conf = pd.read_csv(IDS, index_col=0).reindex(XI.index)
    g["final"], g["depth"] = conf.final_id.astype(str), conf.depth
    srt = g.truth.isin(["Alpha", "Beta"]).to_numpy()
    uns_endo = ~srt & g.call.isin(ENDO).to_numpy()
    nonc = uns_endo & (g.n_any == 0).to_numpy()
    donor = g.donor.astype(str).to_numpy()

    def ref_sum(sel, base):
        r"""reference counts weighted to sel's donor mix"""
        w = np.zeros(len(g))
        for d, f in pd.Series(donor[sel]).value_counts(normalize=True).items():
            m = base & (donor == d) & ~sel
            if m.any():
                w[m] += f / m.sum()
        return (XI.mul(w, axis=0)).sum() * sel.sum()

    # ---------- 1. what sets the candidate pool apart
    rows = []
    pools = {p: pd.read_csv(os.path.join(POOLS, p, "cells.tsv"), sep="\t").cell.to_numpy()
             for p in ("Delta_cand", "Ref_cand", "Alpha_m", "Beta_m")}
    xr = XI.loc[pools["Ref_cand"]].sum()
    for p, cl in pools.items():
        x = XI.loc[cl]
        xs = x.sum()
        allh = x[BASE].sum(1) / x[[b + "_shift" for b in BASE]].sum(1)
        r = {"pool": p, "n": len(cl), "depth_median": float(g.loc[cl, "depth"].median()),
             "cis20k2M_over_depth": float(xs["cis"] / g.loc[cl, "depth"].sum()),
             "hichip_edges_over_shift_median_cell": float(allh.median()),
             "hichip_edges_over_shift_pool": float(xs[BASE].sum() / xs[[b + "_shift" for b in BASE]].sum()),
             **{k: float(v) for k, v in pool_scores(xs, xr).items()}}
        rows.append(r)
    R1 = pd.DataFrame(rows)
    R1.round(4).to_csv(os.path.join(OUT, "deep_dive_pools.csv"), index=False)
    print("\n== 1. pools vs Ref_cand (distance-controlled)\n", R1.round(3).T.to_string(), flush=True)

    # in-house groups with bootstrap
    groups = {"candidates": ~srt & (g.n_pass >= 2).to_numpy(), "strict": ~srt & (g.n_pass >= 3).to_numpy(),
              "delta calls": ~srt & (g.n_dc >= 2).to_numpy()}
    grows = []
    for name, sel in groups.items():
        base = pool_scores(XI[sel].sum(), ref_sum(sel, nonc))
        bt = []
        idx = np.flatnonzero(sel)
        for _ in range(500):
            b = np.zeros(len(g))
            np.add.at(b, rng.choice(idx, len(idx)), 1)
            bt.append(pool_scores(XI.mul(b, axis=0).sum(), ref_sum(sel, nonc))["dscore_delta"])
        null = []
        for _ in range(200):  # random pools of non-candidates with the same donor mix
            m = np.zeros(len(g), bool)
            for d, k in pd.Series(donor[sel]).value_counts().items():
                pick = np.flatnonzero(nonc & (donor == d))
                m[rng.choice(pick, min(k, len(pick)), replace=False)] = True
            null.append(pool_scores(XI[m].sum(), ref_sum(m, nonc))["dscore_delta"])
        grows.append({"group": name, "n": int(sel.sum()), **base, "dscore_delta_lo": np.quantile(bt, .025),
                      "dscore_delta_hi": np.quantile(bt, .975), "null_mean": np.mean(null), "null_sd": np.std(null),
                      "p": float((np.array(null) >= base["dscore_delta"]).mean())})
    # ---------- 2. atlas mixture calibration
    D, A, B = typ == "Delta", typ == "Alpha", typ == "Beta"

    def atlas_ref(sel):
        w = np.zeros(len(typ))
        for d, f in pd.Series(adon[sel]).value_counts(normalize=True).items():
            for t in (A, B):
                m = t & (adon == d) & ~sel
                if m.any():
                    w[m] += f / 2 / m.sum()
        return XA.mul(w, axis=0).sum() * sel.sum()

    cal = []
    for f in (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        v = []
        for _ in range(100):
            n = 146
            nd = int(round(f * n))
            m = np.zeros(len(typ), bool)
            m[rng.choice(np.flatnonzero(D), nd, replace=False)] = True
            m[rng.choice(np.flatnonzero((A | B) & ~m), n - nd, replace=False)] = True
            v.append(pool_scores(XA[m].sum(), atlas_ref(m)))
        v = pd.DataFrame(v)
        cal.append({"delta_fraction": f, **{c: v[c].mean() for c in ("dscore_delta", "score_delta")},
                    "dscore_delta_sd": v.dscore_delta.std()})
    C = pd.DataFrame(cal)
    C.round(4).to_csv(os.path.join(OUT, "deep_dive_calibration.csv"), index=False)
    print("\n== 2. atlas calibration (146-cell pools)\n", C.round(3).to_string(index=False), flush=True)
    slope = np.polyfit(C.delta_fraction, C.dscore_delta, 1)[0]
    for r in grows:
        r["implied_delta_fraction"] = r["dscore_delta"] / slope
        r["implied_lo"], r["implied_hi"] = r["dscore_delta_lo"] / slope, r["dscore_delta_hi"] / slope
    G = pd.DataFrame(grows)
    G.round(4).to_csv(os.path.join(OUT, "deep_dive_groups.csv"), index=False)
    print("\n== in-house groups (distance-controlled delta score; implied delta fraction from atlas slope "
          f"{slope:.3f})\n", G[["group", "n", "dscore_delta", "dscore_delta_lo", "dscore_delta_hi", "null_mean",
                                 "null_sd", "p", "implied_delta_fraction", "implied_lo", "implied_hi", "score_delta",
                                 "dscore_beta", "dscore_alpha"]].round(3).to_string(index=False), flush=True)

    # ---------- 3. single-cell feasibility (atlas)
    def feats(X):
        F = pd.DataFrame(index=X.index)
        for k in ("delta", "alpha", "beta", "shared"):
            F[k] = np.log((X[k] + 1) / (X[k + "_shift"] + 1))
        F["depth"] = np.log(X["cis"] + 1)
        return F

    FA = feats(XA)
    yA = D[A | B | D]
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    pr = cross_val_predict(clf, FA[A | B | D], yA, cv=5, method="predict_proba")[:, 1]
    auc_lr = roc_auc_score(yA, pr)
    auc_d = roc_auc_score(yA, (FA.delta - FA.shared)[A | B | D])
    # precision in the top cells when delta is at 5% prevalence (subsample alpha+beta to 19x delta... use weights)
    o = np.argsort(-pr)
    prev = yA.mean()
    top = o[: int(len(o) * prev)]
    print(f"\n== 3. atlas single-cell: AUROC delta vs alpha+beta, logistic (CV) {auc_lr:.3f}, delta-edge score alone "
          f"{auc_d:.3f}; precision in top {prev:.1%} = {yA[top].mean():.2f} (prevalence {prev:.2f})", flush=True)

    # ---------- 4. HiGLUE-free search
    def search(X, base_mask, donors, refsum, N, label):
        res = []
        for h, (sel_h, test_h) in enumerate((("deltaA", "deltaB"), ("deltaB", "deltaA"))):
            sc = np.log((X[sel_h] + 0.5) / (X[sel_h + "_shift"] + 0.5)) - np.log((X["shared"] + 0.5) / (X["shared_shift"] + 0.5))
            sc = sc.where(base_mask, -np.inf).to_numpy()
            top = np.zeros(len(X), bool)
            top[np.argsort(-sc)[:N]] = True

            def tscore(m):
                xp, xr = X[m].sum(), refsum(m)
                return np.log2(((xp[test_h] / xp[test_h + "_shift"]) / (xp["shared"] / xp["shared_shift"])) /
                               ((xr[test_h] / xr[test_h + "_shift"]) / (xr["shared"] / xr["shared_shift"])))
            obs = tscore(top)
            null = []
            for _ in range(200):
                m = np.zeros(len(X), bool)
                for d, k in pd.Series(donors[top]).value_counts().items():
                    pick = np.flatnonzero(base_mask.to_numpy() & (donors == d))
                    m[rng.choice(pick, min(k, len(pick)), replace=False)] = True
                null.append(tscore(m))
            res.append({"run": label, "half": h, "N": N, "heldout_dscore": obs, "null_mean": np.mean(null),
                        "null_sd": np.std(null), "p": float((np.array(null) >= obs).mean()), "top": top})
        return res

    out4 = []
    # atlas positive control: alpha+beta+delta cells, delta at natural frequency in the atlas (~13%)
    abd = pd.Series(A | B | D, index=XA.index)
    for N in (100, 300):
        for r in search(XA, abd, adon, lambda m: XA[(A | B | D) & ~m].sum() * m.sum() / ((A | B | D) & ~m).sum(),
                        N, "atlas"):
            r["true_delta_in_top"] = float(D[r.pop("top")].mean())
            out4.append(r)
    ue = pd.Series(uns_endo, index=XI.index)
    for N in (100, 294):
        for r in search(XI, ue, donor, lambda m: ref_sum(m, uns_endo & ~m), N, "in-house unsorted endocrine"):
            top = r.pop("top")
            r["cand_in_top"] = float(((g.n_pass >= 2).to_numpy() & top).sum() / top.sum())
            r["delta_called_in_top"] = float(((g.n_dc >= 2).to_numpy() & top).sum() / top.sum())
            r["calls_in_top"] = ";".join(f"{k}:{v}" for k, v in g.call[top].value_counts().items())
            out4.append(r)
    S4 = pd.DataFrame(out4)
    S4.round(4).to_csv(os.path.join(OUT, "deep_dive_search.csv"), index=False)
    print("\n== 4. HiGLUE-free search: select on one half of the delta edges, test on the other\n",
          S4.round(3).to_string(index=False), flush=True)
    print(f"atlas delta prevalence among alpha+beta+delta: {D[A | B | D].mean():.3f}; in-house candidates share of "
          f"unsorted endocrine: {((g.n_pass >= 2).to_numpy() & uns_endo).sum() / uns_endo.sum():.3f}")


if __name__ == "__main__":
    main()
