r"""Validation 2 (2026-12-06): do in-house delta-candidate pools have more contacts at HiChIP delta-enriched edges?

Per-cell raw counts at the HiChIP edge sets (cell_edge_counts.npz). For a pool P against a reference R, set X:
    rate_X = contacts at X edges / contacts at the shared (alpha ~ beta) edges   [also / all cis 20 kb - 2 Mb]
    score_X(P, R) = log2(rate_X(P) / rate_X(R))
Reference R = unsorted endocrine-called cells with no seed >= 15% delta neighbours, weighted to P's donor x call mix
(as validation 1). Null: 200 random pools of those cells with P's size and mix, against the rest.
Positive controls: sorted alpha vs sorted beta and unsorted final-ID alpha vs beta (non-candidates) on the alpha and beta
sets. Writes hichip_score.csv.
"""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = "/home/dmp131/HiGLUE_repo/HiGLUE"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
SHARE = os.path.join(REPO, "paper/figures/figS_delta_share.csv.gz")
IDS = os.path.join(REPO, "islet_benchmark/inhouse_celltype_ids_combined/cells_confidence.csv")
ENDO = ["Alpha", "Beta", "Delta", "Gamma"]
T, N_NULL = 0.15, 200
SETS = ["delta", "alpha", "beta"]


def main():
    E = pd.read_csv(os.path.join(OUT, "edges_hg19.tsv"), sep="\t")
    M = sp.load_npz(os.path.join(OUT, "cell_edge_counts.npz")).tocsc()
    cells = pd.read_csv(os.path.join(OUT, "cell_edge_counts_cells.csv"))
    # per cell x set counts
    S = pd.DataFrame({k: np.asarray(M[:, np.flatnonzero(E.set.to_numpy() == k)].sum(1)).ravel()
                      for k in SETS + ["shared"]}, index=cells.cell)
    S["cis"] = cells.cis_20k_2M.to_numpy()
    s = pd.read_csv(SHARE).query("dataset == 'islet_full'")
    s = s.assign(hit=(s.delta_share >= T) & s.call.isin(ENDO), any_=s.delta_share >= T, dc=s.call == "Delta")
    g = s.groupby("cell").agg(n_pass=("hit", "sum"), n_any=("any_", "sum"), n_dc=("dc", "sum"),
                              truth=("truth", "first"), donor=("donor", "first"),
                              call=("call", lambda x: x.mode().iloc[0])).reindex(S.index)
    g["final"] = pd.read_csv(IDS, index_col=0).final_id.reindex(S.index).astype(str)
    srt = g.truth.isin(["Alpha", "Beta"]).to_numpy()
    nonc = ~srt & g.call.isin(ENDO).to_numpy() & (g.n_any == 0).to_numpy()
    stratum = (g.donor.astype(str) + "|" + g.call.where(g.call.isin(["Alpha", "Beta"]), "other")).to_numpy()
    donor = g.donor.astype(str).to_numpy()
    X = S[SETS + ["shared", "cis"]].to_numpy(float)

    def ref_w(sel, base):
        tgt = pd.Series(stratum[sel]).value_counts(normalize=True)
        w = np.zeros(len(g))
        for k, f in tgt.items():
            m = base & (stratum == k)
            if not m.any():
                m = base & (donor == k.split("|")[0])
            w[m] += f / m.sum()
        return w

    def scores(wp, wr):
        p, r = wp @ X, wr @ X
        out = {}
        for i, k in enumerate(SETS):
            out[f"score_{k}"] = np.log2((p[i] / p[3]) / (r[i] / r[3]))
            out[f"score_{k}_cis"] = np.log2((p[i] / p[4]) / (r[i] / r[4]))
        out["contacts_delta_edges"] = p[0] / max(wp.sum(), 1) * (wp > 0).sum() if wp.sum() else 0
        return out

    rows = []
    groups = {"candidates (>= 2 of 3 seeds)": ~srt & (g.n_pass >= 2).to_numpy(),
              "candidates, strict (3 of 3)": ~srt & (g.n_pass >= 3).to_numpy(),
              "HiGLUE delta calls": ~srt & (g.n_dc >= 2).to_numpy()}
    rng = np.random.default_rng(0)
    for name, sel in groups.items():
        wp = sel.astype(float)
        r = {"group": name, "n": int(sel.sum()), "delta_edge_contacts": int(X[sel, 0].sum()),
             "shared_edge_contacts": int(X[sel, 3].sum()), **scores(wp, ref_w(sel, nonc))}
        wb = ref_w(sel, nonc)
        idx = np.flatnonzero(wb > 0)
        null = []
        for _ in range(N_NULL):
            pick = rng.choice(idx, sel.sum(), replace=False, p=wb[idx] / wb[idx].sum())
            m = np.zeros(len(g), bool)
            m[pick] = True
            null.append(scores(m.astype(float), ref_w(m, nonc & ~m)))
        null = pd.DataFrame(null)
        for k in SETS:
            for suf in ("", "_cis"):
                c = f"score_{k}{suf}"
                r[f"{c}_null_mean"], r[f"{c}_null_sd"] = null[c].mean(), null[c].std()
                r[f"{c}_p"] = float((null[c] >= r[c]).mean())
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if "null_sd" not in k}, flush=True)
    # positive controls
    sa, sb = srt & (g.truth == "Alpha").to_numpy(), srt & (g.truth == "Beta").to_numpy()
    ua, ub = nonc & (g.final == "Alpha").to_numpy(), nonc & (g.final == "Beta").to_numpy()
    for name, p, q in (("control: sorted alpha vs sorted beta", sa, sb), ("control: unsorted alpha vs beta", ua, ub)):
        r = {"group": name, "n": int(p.sum() + q.sum()), **scores(p.astype(float), q.astype(float))}
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "hichip_score.csv"), index=False)


if __name__ == "__main__":
    main()
