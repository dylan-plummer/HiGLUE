r"""HiChIP (GSE245482, hg38, purified alpha/beta/delta/acinar/duct H3K27ac) type-enriched edges, 2026-12-06.
Edges: the consensus table (per-type PET on shared reference edges); node coordinates from the per-type bigBeds.
CPM per type over all consensus edges. Sets (20 kb - 2 Mb):
  delta   PET.delta >= 3 and delta CPM >= 2x alpha CPM and >= 2x beta CPM
  alpha   PET.alpha >= 10 and alpha CPM >= 2x beta CPM      (delta too shallow to require)
  beta    PET.beta  >= 10 and beta CPM  >= 2x alpha CPM
  shared  alpha and beta CPM within 1.25x of each other, both PET >= 10 (endocrine background)
Writes edges_hg38.tsv (all sets) and edges_hg19.tsv (both anchors lifted with kxt439's liftOver, same chrom,
lifted length within 2x)."""
import glob, os, subprocess
import numpy as np, pandas as pd, pyBigWig
R = "/mnt/jinstore/JinLab04/dmp131/pancreas_hichip_GSE245482/raw/"
LO = "/mnt/jinstore/Archive01/kxt439/DeepLoop2.0/liftover/"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DELTA_SCR", "/mnt/jinstore/JinLab04/dmp131/scratch/delta_pseudobulk_20261206")  # data directory: inputs and outputs
nodes = {}
for f in glob.glob(R + "*.bb"):
    b = pyBigWig.open(f)
    for c, s in b.chroms().items():
        for _, _, txt in b.entries(c, 0, s) or []:
            x = txt.split("\t")
            nodes[x[8]] = (x[5], int(x[6]), int(x[7])); nodes[x[13]] = (x[10], int(x[11]), int(x[12]))
t = pd.read_csv(R + "GSE245482_CONSENSUS.LOOPs_EDGEs_combined_refloops_edge_level_zscore.txt.gz", sep="\t")
t = t[t.nid1.isin(nodes) & t.nid2.isin(nodes)].copy()
print("edges with coordinates", len(t), "nodes", len(nodes))
for i, k in ((1, "nid1"), (2, "nid2")):
    co = np.array([nodes[n] for n in t[k]], dtype=object)
    t[f"chr{i}"], t[f"s{i}"], t[f"e{i}"] = co[:, 0], co[:, 1].astype(int), co[:, 2].astype(int)
t = t[(t.chr1 == t.chr2)]
mid = lambda i: (t[f"s{i}"] + t[f"e{i}"]) // 2
t["d"] = (mid(2) - mid(1)).abs()
t = t[(t.d >= 20000) & (t.d <= 2000000)]
P = {k: t[f"PET.{k}"] for k in ("alpha", "beta", "delta")}
tot = {k: P[k].sum() for k in P}
C = {k: P[k] / tot[k] * 1e6 for k in P}
sets = {"delta": (P["delta"] >= 3) & (C["delta"] >= 2 * C["alpha"]) & (C["delta"] >= 2 * C["beta"]),
        "alpha": (P["alpha"] >= 10) & (C["alpha"] >= 2 * C["beta"]),
        "beta": (P["beta"] >= 10) & (C["beta"] >= 2 * C["alpha"]),
        "shared": (P["alpha"] >= 10) & (P["beta"] >= 10) & (C["alpha"] / C["beta"].clip(lower=1e-9)).between(0.8, 1.25)}
rows = []
for k, m in sets.items():
    s = t[m].assign(set=k)
    rows.append(s)
    print(k, int(m.sum()), "median dist", int(s.d.median()))
E = pd.concat(rows)[["id", "set", "nid1", "nid2", "chr1", "s1", "e1", "chr2", "s2", "e2", "d", "PET.alpha", "PET.beta",
                     "PET.delta", "PET.acinar", "PET.duct"]]
E.to_csv(os.path.join(OUT, "edges_hg38.tsv"), sep="\t", index=False)
dl = E[E.set == "delta"]
genes = pd.concat([dl.nid1, dl.nid2]).str.extract(r"\d+P\.(.+)")[0].dropna().value_counts()
print("delta-set promoter genes (top):", genes.head(40).to_dict())
for g in ("SST", "HHEX", "LEPR", "RBP4", "BCHE", "GHSR", "PCSK1", "GCG", "INS", "IAPP", "ARX", "MAFA"):
    print(g, {k: int((pd.concat([E[E.set == k].nid1, E[E.set == k].nid2]).str.endswith("P." + g)).sum()) for k in sets})
# lift both anchors
an = pd.concat([E[["chr1", "s1", "e1"]].set_axis(["c", "s", "e"], axis=1), E[["chr2", "s2", "e2"]].set_axis(["c", "s", "e"], axis=1)]).drop_duplicates()
an["name"] = an.c + ":" + an.s.astype(str) + "-" + an.e.astype(str)
an.to_csv(os.path.join(OUT, "anchors_hg38.bed"), sep="\t", header=False, index=False)
subprocess.run([LO + "liftOver", os.path.join(OUT, "anchors_hg38.bed"), LO + "hg38ToHg19.over.chain.gz",
                os.path.join(OUT, "anchors_hg19.bed"), os.path.join(OUT, "anchors_unmapped.bed")], check=True)
lf = pd.read_csv(os.path.join(OUT, "anchors_hg19.bed"), sep="\t", header=None, names=["c", "s", "e", "name"]).drop_duplicates("name", keep=False).set_index("name")
H = E.copy()
for i in (1, 2):
    nm = H[f"chr{i}"] + ":" + H[f"s{i}"].astype(str) + "-" + H[f"e{i}"].astype(str)
    l = lf.reindex(nm)
    ok = l.c.notna().to_numpy() & ((l.e - l.s).to_numpy() <= 2 * (H[f"e{i}"] - H[f"s{i}"]).to_numpy())
    H[f"chr{i}"], H[f"s{i}"], H[f"e{i}"] = l.c.to_numpy(), l.s.to_numpy(), l.e.to_numpy()
    H = H[ok]
H = H[H.chr1 == H.chr2]
H[["s1", "e1", "s2", "e2"]] = H[["s1", "e1", "s2", "e2"]].astype(int)
H.to_csv(os.path.join(OUT, "edges_hg19.tsv"), sep="\t", index=False)
print("lifted to hg19:", H.set.value_counts().to_dict())
