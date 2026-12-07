r"""Measured steps of the naming chain for example cell types of GAGE-seq cortex (paired RNA, so every scHi-C cell's
type is known) (2026-12-07). Seeds 1-3 of the paper runs; per type T and its usual confuser C (rare_audit_summary.csv):
  contacts   share of T cells classified T against C from the scHi-C cells alone (Fast-Higashi embedding; logistic
             regression, balanced classes, 5-fold cross-validated predictions)
  rna        share of the reference's RNA T cells whose 15 nearest other RNA cells are mostly T (the type is distinct in
             the reference)
  aligned    share of T cells with >= 3 of their 15 RNA neighbours of type T (HiGLUE's joint embedding)
  named      share of T cells HiGLUE's default transfer calls T
Nested (nest_*): share of T cells passing contacts, contacts and aligned, contacts and aligned and named.
Also each type's share of the RNA reference. -> $OUT/chain_steps.csv (mean over seeds) and the paper figure copy
paper/figures/fig_concept_steps.csv.
Usage (repository root): python rare_types/chain_steps.py
"""
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
import evals  # noqa: E402
from fasthigashi_baseline import run_args  # noqa: E402

RUNS = os.environ.get("PAPER_RUNS", "/mnt/jinstore/JinLab04/dmp131/scratch/paper_runs_round8")
OUT = os.environ.get("RARE_OUT", "/mnt/jinstore/JinLab04/dmp131/scratch/rare_types_20261207")
DS, CFG, SEEDS, K = "gageseq_cortex", "500kb_genebody_gadcw", (1, 2, 3), 15
TYPES = ["L2/3 IT CTX a", "L4/5 IT CTX", "Lamp5", "Vip", "L5 PT CTX", "Sncg", "L6b CTX", "Sst b", "Pvalb b", "Meis2"]


def main():
    au = pd.read_csv(os.path.join(REPO, "paper", "figures", "rare_audit_summary.csv")).query("dataset == @DS").set_index("type")
    rows = []
    for seed in SEEDS:
        sd = os.path.join(RUNS, DS, CFG, f"seed{seed}")
        a = ad.read_h5ad(os.path.join(sd, "eval", "embeddings.h5ad"))
        dom = a.obs["domain"].astype(str)
        rna, hic = a[dom == "rna"], a[dom == "hic"]
        lm = evals.get_label_map(run_args(sd)["dset"], hic.obs["celltype"].astype(str), rna.obs["celltype"].astype(str))
        rl = evals.harmonize(rna.obs["celltype"].astype(str), lm)
        xr = np.asarray(rna.obsm["X_glue"])
        nn = NearestNeighbors(n_neighbors=K + 1, metric="cosine").fit(xr)
        lab = rl[nn.kneighbors(np.asarray(hic.obsm["X_glue"]), n_neighbors=K, return_distance=False)]
        rlab = rl[nn.kneighbors(xr, return_distance=False)[:, 1:]]
        truth = hic.obs["celltype"].astype(str).to_numpy()
        pred = hic.obs["pred_celltype_harmonized"].astype(str).to_numpy()
        f = ad.read_h5ad(os.path.join(sd, "eval", "baselines", "fasthigashi", "embeddings.h5ad"))
        xfh = np.asarray(f[hic.obs_names].obsm["X_fh"])
        for t in TYPES:
            conf = au.loc[t, "confuser"]
            m, pair = truth == t, (truth == t) | (truth == conf)
            y = m[pair]
            cv = StratifiedKFold(5, shuffle=True, random_state=0)
            p = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced"), xfh[pair], y, cv=cv)
            rm = rl == t
            c1 = np.asarray(p[y], bool)                      # T cells (in pair order = truth order) classified T
            al = ((lab[m] == t).sum(1) >= 3)
            nm = pred[m] == t
            rows.append({"seed": seed, "type": t, "confuser": conf, "n_hic": int(m.sum()),
                         "ref_share": float(rm.mean()),
                         "contacts": float(p[y].mean()),
                         "rna": float(((rlab[rm] == t).sum(1) > K / 2).mean()),
                         "aligned": float(((lab[m] == t).sum(1) >= 3).mean()),
                         "named": float((pred[m] == t).mean()),
                         # nested: the same cells passing every step so far
                         "nest_contacts": float(c1.mean()), "nest_aligned": float((c1 & al).mean()),
                         "nest_named": float((c1 & al & nm).mean())})
        print(seed, flush=True)
    R = pd.DataFrame(rows).groupby(["type", "confuser"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    R = R.set_index("type").loc[TYPES].reset_index()
    R.round(4).to_csv(os.path.join(OUT, "chain_steps.csv"), index=False)
    R.round(4).to_csv(os.path.join(REPO, "paper", "figures", "fig_concept_steps.csv"), index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
