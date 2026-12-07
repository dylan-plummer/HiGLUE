r"""HiGLUE-free delta search, leak-free (2026-12-06). Like delta_deep_dive.py part 4, but every edge set (delta, shared,
alpha, beta and their shifted copies) is split by chromosome (odd vs even autosomes; X/Y dropped), so selection and test
share no contacts and no denominator. Score per half h: log[(delta_h/delta_h_shift)/(shared_h/shared_h_shift)].
Also: atlas global 'loopiness' (HiChIP edges / shifted) of delta vs alpha, beta cells. -> deep_dive_search_chr.csv"""
import os
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
import delta_deep_dive as dd
rng = np.random.default_rng(3)
BASE = ["delta", "alpha", "beta", "shared"]

def load(tag, gen):
    E = pd.read_csv(os.path.join(OUT, f"edges_{gen}_shift.tsv"), sep="\t")
    M = sp.load_npz(os.path.join(OUT, f"cell_edge_counts{tag}_shift.npz")).tocsc()
    cells = pd.read_csv(os.path.join(OUT, f"cell_edge_counts{tag}_shift_cells.csv"))
    cn = E.chr1.str.replace("chr", "")
    half = np.where(cn.str.isdigit(), np.where(pd.to_numeric(cn, errors="coerce") % 2 == 1, "A", "B"), "")
    X = {}
    for s in BASE:
        for suf in ("", "_shift"):
            for h in ("A", "B", "all"):
                m = (E.set == s + suf).to_numpy() & ((half == h) if h != "all" else (half != ""))
                X[f"{s}{suf}_{h}"] = np.asarray(M[:, np.flatnonzero(m)].sum(1)).ravel()
    X = pd.DataFrame(X, index=cells.cell)
    X["cis"] = cells.cis_20k_2M.to_numpy()
    return X

def cell_score(X, h):
    return (np.log((X[f"delta_{h}"] + .5) / (X[f"delta_shift_{h}"] + .5))
            - np.log((X[f"shared_{h}"] + .5) / (X[f"shared_shift_{h}"] + .5)))

def pool_d(xp, xr, h, s="delta"):
    f = lambda x: (x[f"{s}_{h}"] / x[f"{s}_shift_{h}"]) / (x[f"shared_{h}"] / x[f"shared_shift_{h}"])
    return np.log2(f(xp) / f(xr))

def main():
    XA, XI = load("_atlas", "hg38"), load("", "hg19")
    typ = XA.index.str.split("|").str[0].to_numpy()
    srr = XA.index.str.split("|").str[1].to_numpy()
    adon = pd.read_csv("/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/cells.tsv", sep="\t").set_index("cell").donor.reindex(srr).astype(str).to_numpy()
    D, A, B = typ == "Delta", typ == "Alpha", typ == "Beta"
    # atlas loopiness of delta vs alpha / beta
    loop = lambda x, h="all": x[[f"{b}_{h}" for b in BASE]].sum() / x[[f"{b}_shift_{h}" for b in BASE]].sum()
    print("atlas loopiness (HiChIP edges / shifted): delta %.3f alpha %.3f beta %.3f" % (loop(XA[D].sum()), loop(XA[A].sum()), loop(XA[B].sum())))
    for t, m in (("delta", D), ("alpha", A), ("beta", B)):
        x = XA[m].sum()
        print(f"  atlas {t}: shared edges/shift {x.shared_all / x.shared_shift_all:.3f}")
    # in-house metadata
    s = pd.read_csv(dd.SHARE).query("dataset == 'islet_full'")
    s = s.assign(hit=(s.delta_share >= 0.15) & s.call.isin(dd.ENDO), dc=s.call == "Delta")
    g = s.groupby("cell").agg(n_pass=("hit", "sum"), n_dc=("dc", "sum"), truth=("truth", "first"),
                              donor=("donor", "first"), call=("call", lambda x: x.mode().iloc[0])).reindex(XI.index)
    srt = g.truth.isin(["Alpha", "Beta"]).to_numpy()
    ue = ~srt & g.call.isin(dd.ENDO).to_numpy()
    donor = g.donor.astype(str).to_numpy()
    # single-cell split-half reliability of the delta score: atlas vs in-house
    for nm, X, msk in (("atlas a+b+d", XA, A | B | D), ("in-house unsorted endocrine", XI, ue)):
        a, b = cell_score(X[msk], "A"), cell_score(X[msk], "B")
        print(f"{nm}: split-half (odd vs even chr) correlation of the per-cell delta score r = {np.corrcoef(a, b)[0, 1]:.3f}")
    print("atlas AUROC delta vs a+b, per-cell score, odd chr %.3f even chr %.3f" % (
        roc_auc_score(D[A | B | D], cell_score(XA[A | B | D], "A")), roc_auc_score(D[A | B | D], cell_score(XA[A | B | D], "B"))))
    rows = []
    for nm, X, msk, dn in (("atlas", XA, A | B | D, adon), ("in-house", XI, ue, donor)):
        for N in (100, 294):
            for hs, ht in (("A", "B"), ("B", "A")):
                sc = np.where(msk, cell_score(X, hs), -np.inf)
                top = np.zeros(len(X), bool); top[np.argsort(-sc)[:N]] = True
                ref = msk & ~top
                obs = pool_d(X[top].sum(), X[ref].sum(), ht)
                null = []
                for _ in range(200):
                    m = np.zeros(len(X), bool); m[rng.choice(np.flatnonzero(msk), N, replace=False)] = True
                    null.append(pool_d(X[m].sum(), X[msk & ~m].sum(), ht))
                r = {"data": nm, "N": N, "select": hs, "test": ht, "heldout_dscore": obs, "null_mean": np.mean(null),
                     "null_sd": np.std(null), "z": (obs - np.mean(null)) / np.std(null)}
                if nm == "atlas":
                    r["true_delta_in_top"] = D[top].mean(); r["delta_prev"] = D[msk].mean()
                else:
                    r["cand_in_top"] = ((g.n_pass >= 2).to_numpy() & top).mean() / top.mean()
                    r["cand_prev"] = ((g.n_pass >= 2).to_numpy() & ue).sum() / ue.sum()
                    r["calls"] = ";".join(f"{k}:{v}" for k, v in g.call[top].value_counts().items())
                    r["beta_heldout"] = pool_d(X[top].sum(), X[ref].sum(), ht, "beta")
                    r["alpha_heldout"] = pool_d(X[top].sum(), X[ref].sum(), ht, "alpha")
                rows.append(r)
    R = pd.DataFrame(rows); R.round(4).to_csv(os.path.join(OUT, "deep_dive_search_chr.csv"), index=False)
    print(R.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
