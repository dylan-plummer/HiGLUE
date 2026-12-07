r"""Find-then-confirm for rare cell types on a benchmark dataset with cell-level labels (2026-12-07). The islet delta
procedure (paper fig:s-delta-rare) with known truth (GAGE-seq: each cell's own RNA; other datasets: the authors'
annotation). Datasets and target types in DATASETS; usage: python rare_types/find_confirm.py <dataset>

FIND     cells whose 15 RNA neighbours in HiGLUE's joint embedding hold >= 3 cells of type T, in >= 2 of 3 seeds
         (paper runs; the delta rule), whatever HiGLUE called them.
CONFIRM  pooled contacts at contacts specific to T. With no orthogonal assay (the islet HiChIP), T-specific contacts
         come from the true-type pseudobulks by 5-fold cross-fitting: for the cells of fold k, T- and C-specific
         contacts are chosen from the T and C cells of the other folds (C = the type T is most often mistaken for,
         rare_audit_summary.csv), so no cell is scored on contacts selected from its own reads.
         Contacts: 100 kb bin pairs 200 kb - 2 Mb apart; per distance, the pseudobulk counts are scaled to that
         distance's total and the top / bottom TOP_Q of log2(T / C) (both counts >= MIN_COUNT together) form the T and
         C sets (distance-matched by construction).
         Score of a pool P against a reference Q = log2[(T-set / C-set contacts)(P) / (same)(Q)].
         Reference: the unflagged cells weighted to the candidates' mix of HiGLUE calls (as the islet non-candidates).
CHECK    the candidates' true purity (known here) against the purity implied by a calibration: pools of the
         candidates' size with a fraction f of true T cells, the rest non-T unflagged cells with the candidates' call
         mix (CAL_BG=near: only those with 1-2 RNA neighbours of T in some seed). Implied purity = the candidates' score read off the calibration curve (mean score at each f, made
         monotone, linear between grid points), so it lies in [0, 1]; its interval reads the bootstrap 2.5 / 97.5%
         scores the same way. Also: null of random unflagged pools, power at the candidates' size, and the single-cell
         AUROC (T vs C) of each cell's own contact ratio.
Writes $OUT/find_confirm_<dataset>.csv (per type), find_confirm_<dataset>_calibration.csv, cells_<dataset>.npz
(cache of the per-cell contact matrix). Env: PAPER_RUNS (run root), RARE_OUT (output directory).
"""
import os
import sys
from multiprocessing import Pool

import anndata as ad
import cooler
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
import evals  # noqa: E402
from fasthigashi_baseline import run_args  # noqa: E402

RUNS = os.environ.get("PAPER_RUNS", "/mnt/jinstore/JinLab04/dmp131/scratch/paper_runs_round8")
OUT = os.environ.get("RARE_OUT", "/mnt/jinstore/JinLab04/dmp131/scratch/rare_types_20261207")
CFG, SEEDS, K, FLAG_N = "500kb_genebody_gadcw", (1, 2, 3), 15, 3
AUDIT = os.path.join(REPO, "paper", "figures", "rare_audit_summary.csv")
DMIN, DMAX = 2, 20                       # bin distances (100 kb bins): 200 kb - 2 Mb
TOP_Q, MIN_COUNT, FOLDS = 0.02, 4, 5
# per dataset: 100 kb scool; aligned-but-misnamed types of the audit (default recall < 0.5, own type >= 5x among the
# RNA neighbours) first, then well-named rare controls
DATASETS = {
    "gageseq_cortex": ("/mnt/jinstore/JinLab04/dmp131/scHi-C/GAGEseq/cortex/hic_100kb.scool",
                       ["L6b CTX", "Sncg", "L5 PT CTX", "Sst b", "Meis2", "L2/3 IT RSP", "Pvalb b",
                        "Lamp5", "Vip", "L5/6 NP CTX", "Sst a"]),
    "droplet_cortex": (os.path.join(REPO, "datasets", "droplet_cortex", "hic_100kb.scool"),
                       ["CLAGL", "NPGL", "ITL6GL", "D12MSN", "OPC", "OGC"]),
    "human_brain": (os.path.join(REPO, "datasets", "human_brain", "hic_100kb.scool"),
                    ["L6-CT", "Pvalb-ChC", "L5/6-NP", "L4-IT", "Lamp5"]),
    "islet_atlas": (os.path.join(REPO, "datasets", "islet_atlas", "hic_100kb.scool"),
                    ["Delta", "PSC_Quiescent", "Macrophage", "Endothelial"]),
}
DS = os.environ.get("RARE_DS") or (sys.argv[1] if len(sys.argv) > 1 else "gageseq_cortex")
SCOOL, TARGETS = DATASETS[DS]
# calibration background of non-T cells: "random" (unflagged, the candidates' call mix; default) or "near" (the same,
# restricted to cells with 1-2 RNA neighbours of T in some seed, more like the misflagged cells of a pool)
CAL_BG = os.environ.get("CAL_BG", "random")
SFX = "" if CAL_BG == "random" else f"_{CAL_BG}"
FRACS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_DRAW = 200
RNG = np.random.default_rng(0)


def _cell(args):
    name, nb = args
    c = cooler.Cooler(f"{SCOOL}::/cells/{name}.100kb")
    px = c.pixels()[:]
    chrom_of = _CHROM
    b1, b2 = px.bin1_id.to_numpy(), px.bin2_id.to_numpy()
    d = b2 - b1
    ok = (chrom_of[b1] == chrom_of[b2]) & (d >= DMIN) & (d <= DMAX)
    col = b1[ok].astype(np.int64) * (DMAX - DMIN + 1) + (d[ok] - DMIN)
    return col, px["count"].to_numpy()[ok].astype(np.float32)


def _init(chrom):
    global _CHROM
    _CHROM = chrom


def load_matrix(cells):
    path = os.path.join(OUT, f"cells_{DS}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if list(z["cells"]) == list(cells):
            return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    c0 = cooler.Cooler(f"{SCOOL}::/cells/{cells[0]}.100kb")
    chrom = pd.factorize(c0.bins()["chrom"][:])[0]
    nb = len(chrom)
    with Pool(16, initializer=_init, initargs=(chrom,)) as p:
        res = p.map(_cell, [(n, nb) for n in cells], chunksize=8)
    indptr = np.r_[0, np.cumsum([len(r[0]) for r in res])]
    X = sp.csr_matrix((np.concatenate([r[1] for r in res]), np.concatenate([r[0] for r in res]), indptr),
                      shape=(len(cells), nb * (DMAX - DMIN + 1)))
    X.sum_duplicates()
    np.savez(path, data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape), cells=np.array(cells))
    return X


def flags(cells):
    r"""per cell: number of seeds with >= FLAG_N RNA neighbours of each type; HiGLUE's call (mode of seeds)"""
    cnt, calls, nmax = {}, [], {}
    for seed in SEEDS:
        sd = os.path.join(RUNS, DS, CFG, f"seed{seed}")
        a = ad.read_h5ad(os.path.join(sd, "eval", "embeddings.h5ad"))
        dom = a.obs["domain"].astype(str)
        rna, hic = a[dom == "rna"], a[dom == "hic"]
        lm = evals.get_label_map(run_args(sd)["dset"], hic.obs["celltype"].astype(str), rna.obs["celltype"].astype(str))
        rl = evals.harmonize(rna.obs["celltype"].astype(str), lm)
        idx = NearestNeighbors(n_neighbors=K, metric="cosine").fit(np.asarray(rna.obsm["X_glue"])).kneighbors(
            np.asarray(hic.obsm["X_glue"]), return_distance=False)
        lab = rl[idx]
        pos = pd.Series(np.arange(hic.n_obs), index=hic.obs_names.astype(str)).reindex(cells).to_numpy()
        for t in TARGETS:
            cnt[t] = cnt.get(t, 0) + ((lab == t).sum(1)[pos] >= FLAG_N).astype(int)
            nmax[t] = np.maximum(nmax.get(t, 0), (lab == t).sum(1)[pos])
        calls.append(hic.obs["pred_celltype_harmonized"].astype(str).to_numpy()[pos])
        truth = hic.obs["celltype"].astype(str).to_numpy()[pos]
    call = pd.DataFrame(calls).mode(axis=0).iloc[0].to_numpy()
    flags.maxcount = nmax  # per type: the most RNA neighbours of that type in any seed
    return cnt, call, truth


def type_sets(X, d_of, rows_t, rows_c):
    r"""T- and C-specific feature indices from the pseudobulks of rows_t, rows_c (distance-matched)"""
    t = np.asarray(X[rows_t].sum(0)).ravel()
    c = np.asarray(X[rows_c].sum(0)).ravel()
    ts, cs = [], []
    for d in range(DMAX - DMIN + 1):
        m = np.flatnonzero((d_of == d) & (t + c >= MIN_COUNT))
        if len(m) < 50:
            continue
        r = np.log2((t[m] + 0.5) / (t[d_of == d].sum()) / ((c[m] + 0.5) / c[d_of == d].sum()))
        k = max(1, int(TOP_Q * len(m)))
        o = np.argsort(r)
        ts.append(m[o[-k:]]), cs.append(m[o[:k]])
    return np.concatenate(ts), np.concatenate(cs)


def score(a, b, w_p, w_q):
    return np.log2((w_p @ a / (w_p @ b)) / (w_q @ a / (w_q @ b)))


def main():
    os.makedirs(OUT, exist_ok=True)
    au = pd.read_csv(AUDIT).query("dataset == @DS").set_index("type")
    sd = os.path.join(RUNS, DS, CFG, "seed1")
    a = ad.read_h5ad(os.path.join(sd, "eval", "embeddings.h5ad"))
    cells = a.obs_names[a.obs["domain"].astype(str) == "hic"].astype(str).tolist()
    cnt, call, truth = flags(cells)
    X = load_matrix(cells)
    d_of = np.arange(X.shape[1]) % (DMAX - DMIN + 1)
    print("cells", X.shape[0], "features", X.shape[1], "contacts in range per cell (median)",
          int(np.median(np.asarray(X.sum(1)).ravel())), flush=True)
    folds = np.zeros(len(cells), int)
    for k, (_, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(cells, truth)):
        folds[te] = k
    rows, cal = [], []
    for t in TARGETS:
        conf = au.loc[t, "confuser"]
        a_, b_ = np.zeros(len(cells)), np.zeros(len(cells))
        for k in range(FOLDS):
            tr = folds != k
            ts, cs = type_sets(X, d_of, np.flatnonzero(tr & (truth == t)), np.flatnonzero(tr & (truth == conf)))
            te = np.flatnonzero(folds == k)
            a_[te] = np.asarray(X[te][:, ts].sum(1)).ravel()
            b_[te] = np.asarray(X[te][:, cs].sum(1)).ravel()
        isT, flag = truth == t, cnt[t] >= 2
        n = int(flag.sum())
        # single cells, T vs C
        pair = isT | (truth == conf)
        auc = roc_auc_score(isT[pair], np.log((a_[pair] + 0.5) / (b_[pair] + 0.5)))
        if n < 5:
            rows.append({"type": t, "confuser": conf, "n_type": int(isT.sum()), "n_flag": n, "auroc_contacts": auc})
            print(t, "too few flagged cells", n, flush=True)
            continue
        # reference: unflagged cells weighted to the candidates' call mix
        mix = pd.Series(call[flag]).value_counts(normalize=True)
        un = ~flag
        base = pd.Series(call[un]).value_counts(normalize=True)
        w_q = np.where(un, pd.Series(call).map(mix / base).fillna(0).to_numpy(), 0.0)
        w_p = flag.astype(float)
        obs = score(a_, b_, w_p, w_q)
        cand = np.flatnonzero(flag)
        boot = []
        for _ in range(500):
            w = np.bincount(RNG.choice(cand, n), minlength=len(cells)).astype(float)
            boot.append(score(a_, b_, w, w_q))
        pool_un = {c: np.flatnonzero(un & (call == c)) for c in mix.index}
        near = un & ~isT
        if CAL_BG == "near":  # calibration background: unflagged non-T cells with 1-2 T neighbours in some seed
            near &= (flags.maxcount[t] >= 1)
        pool_unT = {c: np.flatnonzero(near & (call == c)) for c in mix.index}

        fallback = {id(pool_un): np.flatnonzero(un), id(pool_unT): np.flatnonzero(near)}

        def draw_mix(k, pools):
            r"""k cells with the candidates' call mix; a call with fewer than 5 such cells draws from all of them"""
            w = np.zeros(len(cells))
            cs = RNG.choice(mix.index.to_numpy(), k, p=mix.to_numpy())
            for c, m in pd.Series(cs).value_counts().items():
                src = pools[c] if len(pools[c]) >= 5 else fallback[id(pools)]
                np.add.at(w, RNG.choice(src, m, replace=len(src) < m), 1)
            return w
        null = np.array([score(a_, b_, draw_mix(n, pool_un), w_q) for _ in range(N_DRAW)])
        allT = np.flatnonzero(isT)
        curve = []
        for f in FRACS:
            kT = int(round(f * n))
            v = []
            for _ in range(N_DRAW):
                w = draw_mix(n - kT, pool_unT)
                if kT:
                    np.add.at(w, RNG.choice(allT, kT, replace=len(allT) < kT), 1)
                v.append(score(a_, b_, w, w_q))
            v = np.array(v)
            curve.append({"type": t, "n": n, "fraction": f, "score_mean": v.mean(), "score_sd": v.std(),
                          "power": float((v > np.quantile(null, 0.95)).mean())})
        C = pd.DataFrame(curve)
        cal.append(C)
        slope = np.polyfit(C.fraction, C.score_mean, 1)[0]
        mono = np.maximum.accumulate(C.score_mean.to_numpy())
        purity = lambda v: float(np.interp(v, mono, C.fraction.to_numpy())) if mono[-1] > mono[0] else np.nan
        oracle = score(a_, b_, isT.astype(float), w_q)
        r = {"type": t, "confuser": conf, "n_type": int(isT.sum()), "n_flag": n,
             "true_purity": float(isT[flag].mean()), "flag_recall": float(flag[isT].mean()),
             "recall_default": float((call[isT] == t).mean()), "score": obs,
             "score_lo": np.quantile(boot, 0.025), "score_hi": np.quantile(boot, 0.975),
             "null_mean": null.mean(), "null_sd": null.std(), "p": float((null >= obs).mean()),
             "slope": slope, "implied_purity": purity(obs), "implied_lo": purity(np.quantile(boot, 0.025)),
             "implied_hi": purity(np.quantile(boot, 0.975)), "implied_linear": obs / slope, "oracle_score": oracle,
             "power_at_n_pure": float(C.loc[C.fraction == 1, "power"].iloc[0]),
             "auroc_contacts": auc, "auroc_embedding": au.loc[t, "auroc_confuser"]}
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    R = pd.DataFrame(rows)
    R.insert(0, "dataset", DS)
    R.insert(1, "cal_bg", CAL_BG)
    R.round(4).to_csv(os.path.join(OUT, f"find_confirm_{DS}{SFX}.csv"), index=False)
    pd.concat(cal).assign(dataset=DS).round(4).to_csv(os.path.join(OUT, f"find_confirm_{DS}{SFX}_calibration.csv"),
                                                      index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
