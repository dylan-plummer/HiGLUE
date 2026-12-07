r"""Pseudobulk pools of the in-house delta candidates and matched controls (2026-12-06).

Candidates = figS_delta panel d: unsorted cells whose 15 RNA neighbours are >= 15% RNA delta AND that HiGLUE called an
endocrine type, in >= 2 of 3 seeds (294). Controls, each 294 cells, disjoint, from unsorted cells with no seed
>= 15% delta:
  Delta_cand  the candidates
  Ref_cand    endocrine-called (mode of seeds) non-candidates matched to the candidates' donor x call (alpha / beta /
              other) mix and per-cell depth (nearest depth within the stratum, without replacement)
  Alpha_m     final-ID alpha cells, matched to the candidates' donors and depth
  Beta_m      final-ID beta cells, likewise
Writes <OUT>/<pool>/cells.tsv + cells.md5 (loop_redo_pools.write_pool) and <OUT>/plan.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

REPO = "/home/dmp131/HiGLUE_repo/HiGLUE"
sys.path.insert(0, os.path.join(REPO, "islet_benchmark"))
import hicorr_pools as hp  # noqa: E402
from loop_redo_pools import write_pool  # noqa: E402

OUT = "/mnt/jinstore/JinLab04/dmp131/scHi-C/islet/pseudobulk_delta"
SHARE = os.path.join(REPO, "paper/figures/figS_delta_share.csv.gz")
IDS = os.path.join(REPO, "islet_benchmark/inhouse_celltype_ids_combined/cells_confidence.csv")
ENDO = ["Alpha", "Beta", "Delta", "Gamma"]
T = 0.15


def main():
    s = pd.read_csv(SHARE).query("dataset == 'islet_full'")
    s = s.assign(hit=(s.delta_share >= T) & s.call.isin(ENDO), any_=s.delta_share >= T)
    g = s.groupby("cell").agg(n_pass=("hit", "sum"), n_any=("any_", "sum"), truth=("truth", "first"),
                              donor=("donor", "first"), call=("call", lambda x: x.mode().iloc[0]))
    conf = pd.read_csv(IDS, index_col=0)
    g["depth"] = conf.depth.reindex(g.index)
    g["final"] = conf.final_id.reindex(g.index).astype(str)
    assert g.depth.notna().all()
    uns = ~g.truth.isin(["Alpha", "Beta"])
    cand = g[uns & (g.n_pass >= 2)]
    pool_free = g[uns & (g.n_any == 0)].copy()
    print(len(cand), "candidates;", len(pool_free), "unsorted cells never delta-enriched")
    used = set()

    def match(target, base, keys):
        r"""for each target cell, the unused base cell of the same keys with the nearest depth"""
        pick = []
        for k, tg in target.groupby(keys):
            b = base[(base[keys] == pd.Series(k if isinstance(k, tuple) else (k,), index=keys)).all(1)]
            b = b[~b.index.isin(used)]
            if len(b) < len(tg) and len(keys) > 1:  # e.g. delta-called candidates: any call of the same donor
                b = base[(base[keys[0]] == (k[0] if isinstance(k, tuple) else k)) & ~base.index.isin(used)]
                print(f"stratum {k}: fallback to the donor's cells ({len(b)})")
            if len(b) < len(tg):
                raise SystemExit(f"stratum {k}: {len(b)} base cells for {len(tg)} targets")
            free = b.depth.copy()
            for _, d in tg.depth.sort_values(ascending=False).items():
                c = (free - d).abs().idxmin()
                pick.append(c)
                used.add(c)
                free = free.drop(c)
        return pick

    cand = cand.assign(cg=cand.call.where(cand.call.isin(["Alpha", "Beta"]), "other"))
    base = pool_free[pool_free.call.isin(ENDO)].assign(cg=lambda x: x.call.where(x.call.isin(["Alpha", "Beta"]), "other"))
    pools = {"Delta_cand": list(cand.index)}
    used |= set(cand.index)
    pools["Ref_cand"] = match(cand, base, ["donor", "cg"])
    pools["Alpha_m"] = match(cand, pool_free[pool_free.final == "Alpha"], ["donor"])
    pools["Beta_m"] = match(cand, pool_free[pool_free.final == "Beta"], ["donor"])
    ref = pd.read_csv(os.path.join(REPO, hp.HIC_REF), sep="\t").drop_duplicates("cell").set_index("cell")
    plan = []
    for name, cells in pools.items():
        rows = []
        for c in cells:
            b = int(ref.loc[c, "batch"])
            nm = c[len(hp.PREFIX_13):] if b == 13 and c.startswith(hp.PREFIX_13) else c
            cis, trans = (os.path.join(hp.FRAG_DIRS[b], f"frag_loop.{nm}.{x}") for x in ("cis.filter", "trans"))
            assert os.path.exists(cis) and os.path.exists(trans), c
            rows.append((c, cis, trans))
        write_pool(OUT, name, pd.DataFrame(rows, columns=["cell", "cis", "trans"]))
        sub = g.loc[cells]
        plan.append({"pool": name, "cells": len(cells), "depth_sum": int(sub.depth.sum()),
                     "depth_median": float(sub.depth.median()),
                     "donors": ";".join(f"{k}:{v}" for k, v in sub.donor.value_counts().sort_index().items()),
                     "calls": ";".join(f"{k}:{v}" for k, v in sub.call.value_counts().items())})
    P = pd.DataFrame(plan)
    P.to_csv(os.path.join(OUT, "plan.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(P.to_string(index=False))


if __name__ == "__main__":
    main()
