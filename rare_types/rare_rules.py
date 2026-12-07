r"""Rare cell types: a rare-type-aware label transfer (analysis 1) and why some rare types are not aligned (analysis 3)
(2026-12-07). Re-reads the paper runs (PAPER_RUNS, seeds 1-3; no retraining). Rare = under 5% of the RNA reference
(RNA labels mapped to the scHi-C vocabulary).

Analysis 1, transfer rules scored on the default runs of the nine datasets with cell-level labels:
  default      the run's own calls (majority of the 15 RNA neighbours)
  flag         a cell takes rare type T when >= 3 of its 15 RNA neighbours are T (the most frequent such T)
  flag_rna     as flag, with a per-type threshold k_T set on the RNA reference alone (no scHi-C labels): the smallest
               k in 2..10 at which, among RNA cells (their 15 nearest other RNA cells), those with >= k T neighbours are
               at least half T; types never reaching it keep the default
  flag_2of3    flag in >= 2 of the 3 seeds (the same calls for every seed)
  Per dataset and seed: balanced accuracy, macro F1, accuracy; median recall / precision over the rare types; mean
  recall over the abundant types. -> rare_rules.csv (per dataset, seed, rule), rare_rules_types.csv (per type).
Analysis 3, every rare type in the default run and the training arms (unpaired: no composition weights, soft
  estimate, reference matched to the annotation; paired: training on the pairs): recall and own-type enrichment among
  the RNA neighbours; the RNA types its scHi-C cells' neighbours are (top three); how distinct the type is within the
  RNA reference (share of own type among the 15 nearest RNA cells of its RNA cells). -> rare_arms.csv.
Env: PAPER_RUNS, RARE_OUT. Usage (repository root): python rare_types/rare_rules.py
"""
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
import evals  # noqa: E402
from fasthigashi_baseline import run_args  # noqa: E402

RUNS = os.environ.get("PAPER_RUNS", "/mnt/jinstore/JinLab04/dmp131/scratch/paper_runs_round8")
OUT = os.environ.get("RARE_OUT", "/mnt/jinstore/JinLab04/dmp131/scratch/rare_types_20261207")
DEFAULT = "500kb_genebody_gadcw"
DATASETS = ["hires_brain", "droplet_cortex", "gageseq_cortex", "gageseq_bm", "hires_embryo_full_nomito", "pfc",
            "pfc_full", "human_brain", "islet_atlas"]
UNPAIRED = {"pfc", "pfc_full", "human_brain", "islet_atlas"}
ARMS_UNPAIRED = {"no weights": DEFAULT + "-train-c60960a6", "soft estimate": DEFAULT + "-train-306d780b",
                 "reference matched": DEFAULT + "-train-e63e5b4e"}
ARMS_PAIRED = {"paired training": DEFAULT + "-train-97a56bed"}
SEEDS, K, FLAG_N, RARE = (1, 2, 3), 15, 3, 0.05
UNLAB = ("Unknown", "Other", "nan", "NA", "None", "Unk")


def load(ds, cfg, seed):
    sd = os.path.join(RUNS, ds, cfg, f"seed{seed}")
    p = os.path.join(sd, "eval", "embeddings.h5ad")
    if not os.path.exists(p):
        return None
    a = ad.read_h5ad(p)
    dom = a.obs["domain"].astype(str)
    rna, hic = a[dom == "rna"], a[dom == "hic"]
    lm = evals.get_label_map(run_args(sd)["dset"], hic.obs["celltype"].astype(str), rna.obs["celltype"].astype(str))
    rl = evals.harmonize(rna.obs["celltype"].astype(str), lm)
    xr, xh = np.asarray(rna.obsm["X_glue"]), np.asarray(hic.obsm["X_glue"])
    nn = NearestNeighbors(n_neighbors=K + 1, metric="cosine").fit(xr)
    lab = rl[nn.kneighbors(xh, n_neighbors=K, return_distance=False)]
    rr = nn.kneighbors(xr, return_distance=False)[:, 1:]     # RNA -> other RNA cells
    return dict(cells=hic.obs_names.astype(str).to_numpy(), truth=hic.obs["celltype"].astype(str).to_numpy(),
                pred=hic.obs["pred_celltype_harmonized"].astype(str).to_numpy(), lab=lab, rl=rl, rlab=rl[rr])


def rna_thresholds(d, rare):
    r"""per rare type: smallest k (2..10) at which RNA cells with >= k T neighbours (of 15 other RNA cells) are >= half T"""
    out = {}
    for t in rare:
        c = (d["rlab"] == t).sum(1)
        for k in range(2, 11):
            m = c >= k
            if m.sum() and (d["rl"][m] == t).mean() >= 0.5:
                out[t] = k
                break
    return out


def apply_flag(pred, lab, rare, thr):
    r"""rare type T overrides the call when its neighbour count reaches thr[T] (the most frequent such T)"""
    p = pred.copy()
    best = np.zeros(len(p))
    for t in rare:
        if t not in thr:
            continue
        c = (lab == t).sum(1)
        m = (c >= thr[t]) & (c > best)
        p[m], best[m] = t, c[m]
    return p


def scores(truth, p, rare, abundant):
    ok = ~pd.Series(truth).isin(UNLAB).to_numpy()
    t, p = truth[ok], p[ok]
    types = np.unique(t)
    rec = {k: (p[t == k] == k).mean() for k in types}
    prec = {k: (t[p == k] == k).mean() if (p == k).any() else np.nan for k in types}
    r = [k for k in types if k in rare]
    a = [k for k in types if k in abundant]
    return {"balanced_accuracy": float(np.mean(list(rec.values()))), "accuracy": float((t == p).mean()),
            "macro_f1": float(f1_score(t, p, labels=types, average="macro")),
            "rare_recall": float(np.median([rec[k] for k in r])) if r else np.nan,
            "rare_precision": float(np.nanmedian([prec[k] for k in r])) if r else np.nan,
            "abundant_recall": float(np.mean([rec[k] for k in a])) if a else np.nan}, rec, prec


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, trows, arows = [], [], []
    for ds in DATASETS:
        runs = {s: load(ds, DEFAULT, s) for s in SEEDS}
        d1 = runs[1]
        freq = pd.Series(d1["rl"]).value_counts(normalize=True)
        tr = pd.Series(d1["truth"])
        present = set(tr[~tr.isin(UNLAB)].value_counts().loc[lambda v: v >= 10].index)
        rare = [t for t in freq.index if freq[t] < RARE and t in present]
        abundant = [t for t in present if freq.get(t, 0) >= RARE]
        # flag counts over seeds (cells aligned by name)
        order = d1["cells"]
        nflag = {t: 0 for t in rare}
        for s, d in runs.items():
            pos = pd.Series(np.arange(len(d["cells"])), index=d["cells"]).reindex(order).to_numpy()
            for t in rare:
                nflag[t] = nflag[t] + ((d["lab"] == t).sum(1)[pos] >= FLAG_N)
        for s, d in runs.items():
            pos = pd.Series(np.arange(len(order)), index=order).reindex(d["cells"]).to_numpy()
            thr_rna = rna_thresholds(d, rare)
            cons = d["pred"].copy()
            best = np.zeros(len(cons))
            for t in rare:
                c = nflag[t][pos]
                m = (c >= 2) & (c > best)
                cons[m], best[m] = t, c[m]
            rules = {"default": d["pred"], "flag": apply_flag(d["pred"], d["lab"], rare, {t: FLAG_N for t in rare}),
                     "flag_rna": apply_flag(d["pred"], d["lab"], rare, thr_rna), "flag_2of3": cons}
            for name, p in rules.items():
                sc, rec, prec = scores(d["truth"], p, set(rare), set(abundant))
                rows.append({"dataset": ds, "seed": s, "rule": name, "n_rare": len(rare), **sc})
                for t in rare:
                    if t in rec:
                        trows.append({"dataset": ds, "seed": s, "rule": name, "type": t, "ref_share": freq[t],
                                      "recall": rec[t], "precision": prec[t], "k_rna": thr_rna.get(t, np.nan)})
            print(ds, s, {r["rule"]: round(r["balanced_accuracy"], 3) for r in rows if r["dataset"] == ds and r["seed"] == s},
                  flush=True)
        # analysis 3: arms
        arms = {"default": DEFAULT, **(ARMS_UNPAIRED if ds in UNPAIRED else ARMS_PAIRED)}
        for arm, cfg in arms.items():
            for s in SEEDS:
                d = runs[s] if arm == "default" else load(ds, cfg, s)
                if d is None:
                    continue
                fr = pd.Series(d["rl"]).value_counts(normalize=True)
                for t in rare:
                    m = d["truth"] == t
                    if m.sum() < 10:
                        continue
                    sh = (d["lab"][m] == t).mean(1)
                    top = pd.Series(d["lab"][m].ravel()).value_counts(normalize=True).head(3)
                    rm = d["rl"] == t
                    arows.append({"dataset": ds, "arm": arm, "seed": s, "type": t, "n_hic": int(m.sum()),
                                  "ref_share": float(fr.get(t, 0)), "n_rna": int(rm.sum()),
                                  "recall": float((d["pred"][m] == t).mean()),
                                  "nbr_enrich": float(sh.mean() / max(fr.get(t, 0), 1e-9)),
                                  "rna_self_share": float((d["rlab"][rm] == t).mean()) if rm.any() else np.nan,
                                  "top_neighbour_types": "; ".join(f"{k} {v:.2f}" for k, v in top.items())})
            print(ds, arm, "done", flush=True)
    R, T, A = pd.DataFrame(rows), pd.DataFrame(trows), pd.DataFrame(arows)
    R.round(4).to_csv(os.path.join(OUT, "rare_rules.csv"), index=False)
    T.round(4).to_csv(os.path.join(OUT, "rare_rules_types.csv"), index=False)
    A.round(4).to_csv(os.path.join(OUT, "rare_arms.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(R.groupby(["dataset", "rule"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(R.groupby("rule").mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
