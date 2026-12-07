# Islet δ cells: HiChIP contacts, pools and loops

Analyses behind Supplementary Figure `fig:s-delta-rare` (`paper/figures/make_figS_delta_rare.py`) and
Supplementary Methods `sec:s-delta-hichip` (2026-12-06/07).

Scripts read and write in a data directory, `$DELTA_SCR`. The default is
`/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206`. Pools are written to
`/mnt/jinstore/JinLab04/dmp131/scHi-C/islet/pseudobulk_delta` (in-house) and
`/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/pools_depthmatch` (atlas). Use the `higlue` conda env.
Run only one DeepLoop2 job at a time, because it is memory-heavy.

| Step | Script | Output (in `$DELTA_SCR` unless noted) |
|---|---|---|
| 1 | `hichip_edges.py` | HiChIP (GSE245482) type-enriched contact sets: `edges_hg38.tsv`, `edges_hg19.tsv` |
| 2 | `make_shift_edges.py` | distance-matched shifted copies: `edges_{hg19,hg38}_shift.tsv` |
| 3 | `cell_edge_counts.py` (`EDGES_SUFFIX=_shift TAG_EXTRA=_shift`; `ATLAS=1` for the atlas) | per-cell contacts at the sets: `cell_edge_counts*.npz` |
| 4 | `hichip_score.py`, `hichip_score_atlas.py` | first-pass pool scores (superseded by step 8) |
| 5 | `make_pools.py`, then `run_pools.sh` (HiCorr + DeepLoop2) | in-house candidate / non-candidate / α / β pools |
| 6 | `after_pools.sh` → `pool_analysis.py` | DeepLoop2 at the HiChIP sets, pool loops |
| 7 | `make_atlas_dm.py`, then `run_atlas_dm.sh` (HiCorr + DeepLoop2, `make_shiftfix.py`, `specific_loops.py`) | depth-matched atlas α / β pools |
| 8 | `delta_deep_dive.py` | distance-controlled δ score, calibration, single-cell AUROC (`deep_dive_*.csv`) |
| 9 | `delta_search_chrsplit.py` | label-free search for δ cells (odd/even chromosome split) |
| 10 | `specific_loops.py` (`POOLDIR POOLS TAG GEN`) | pool-specific loops by DeepLoop2 alone (`specific_loops_<TAG>*`) |
| 11 | `delta_loops.py` | atlas δ loops with raw-read support, lifted to the in-house pools |
| 12 | `type_loops.py` | raw-read-supported type-specific loops of δ / α / β, genes enriched in the type (`type_loops*.csv`) |
| 13 | `replicate_loops.py` | the step-12 loops in the in-house pools vs random loops (`replicate_loops.csv`) |

Figure data: `paper/figures/figS_delta_hichip_prepare.py` (steps 8 and 10) and `figS_delta_rare_prepare.py` (steps 12 and 13).
