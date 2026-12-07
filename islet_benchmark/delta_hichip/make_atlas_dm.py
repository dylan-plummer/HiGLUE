r"""Depth-matched atlas pools (2026-12-06): Alpha_dm / Beta_dm = random atlas alpha / beta cells of each donor until
their cis 20 kb - 2 Mb contacts reach the atlas Delta pool's for that donor (shortfall topped up from the other donors).
Writes islet_atlas_loops/pools_depthmatch/cells.tsv (cell, group, cis, trans) for run_pipeline.sh, and plan.csv."""
import numpy as np, pandas as pd
OUT = "/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/pools_depthmatch"
c = pd.read_csv(os.path.join(os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206"), "cell_edge_counts_atlas_cells.csv"))
c["type"], c["srr"] = c.cell.str.split("|").str[0], c.cell.str.split("|").str[1]
c["donor"] = pd.read_csv("/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/cells.tsv", sep="\t").set_index("cell").donor.reindex(c.srr).values
paths = pd.concat([pd.read_csv(f"/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/pools/{t}/cells.tsv", sep="\t") for t in ("Alpha", "Beta")]).set_index("cell")
rng = np.random.default_rng(11)
tgt = c[c.type == "Delta"].groupby("donor").cis_20k_2M.sum()
rows, plan = [], []
for t in ("Alpha", "Beta"):
    pool = c[c.type == t].sample(frac=1, random_state=11)
    pick, short = [], 0.0
    for d, need in tgt.items():
        g = pool[pool.donor == d]
        cs = g.cis_20k_2M.cumsum()
        k = int(np.searchsorted(cs.to_numpy(), need) + 1)
        sel = g.iloc[:k]
        short += max(0.0, need - sel.cis_20k_2M.sum())
        pick += list(sel.srr)
    rest = pool[~pool.srr.isin(pick)]
    if short > 0:
        cs = rest.cis_20k_2M.cumsum()
        pick += list(rest.srr.iloc[: int(np.searchsorted(cs.to_numpy(), short) + 1)])
    sub = c[(c.type == t) & c.srr.isin(pick)]
    plan.append({"group": f"{t}_dm", "cells": len(sub), "cis_20k_2M": int(sub.cis_20k_2M.sum()),
                 "delta_cis_20k_2M": int(tgt.sum()), "donors": sub.donor.value_counts().to_dict()})
    for s in pick:
        rows.append((s, f"{t}_dm", paths.loc[s, "cis"], paths.loc[s, "trans"]))
pd.DataFrame(rows, columns=["cell", "group", "cis", "trans"]).to_csv(f"{OUT}/cells.tsv", sep="\t", index=False)
P = pd.DataFrame(plan); P.to_csv(f"{OUT}/plan.csv", index=False); print(P.to_string(index=False))
print("delta per donor:", tgt.to_dict())
