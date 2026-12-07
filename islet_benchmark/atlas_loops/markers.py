r"""
Marker genes per islet atlas loop pool (Acinar, Alpha, Beta, Delta, Ductal, Gamma), agreed by both RNA references.

Per reference (PancDB, in-house drop-seq; raw counts, library-normalized to 1e4): mean expression and detection per
type; log2 fold change of the type over the highest other type (pseudo-count 0.01). A gene is a marker of a type when
it is detected in >= --min_det of that type's cells and its fold change is >= --min_lfc in both references; ranked by
the smaller of the two fold changes, at most --top per type. TSS from the hg38 GTF (protein-coding genes).
Output: <out>/markers.csv (type, gene, lfc_pancdb, lfc_dropseq, det_*, lfc_min, rank, chrom, tss)
Usage: python islet_benchmark/atlas_loops/markers.py [--out DIR]
"""
import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GTF38 = os.path.join(REPO, "datasets", "_shared", "genomes", "hg38.gtf")
RNA = {"pancdb": ("/mnt/jinstore/JinLab02/dmp131/scRNA/pancdb/data.h5ad", "CellType"),
       "dropseq": ("/mnt/jinstore/JinLab02/dmp131/scRNA/in_house/islet_processed.h5ad", "CellType")}
TYPES = {"Alpha": "Alpha", "Alpha_Proliferating": "Alpha", "Proliferating_Alpha": "Alpha", "Beta": "Beta",
         "Delta": "Delta", "PP": "Gamma", "Acinar_1": "Acinar", "Acinar_S100A6": "Acinar", "Acinar": "Acinar",
         "Duct_1": "Ductal", "Duct_SFRP5": "Ductal", "Duct_TFF1": "Ductal", "Duct_sub1": "Ductal",
         "Duct_sub2": "Ductal"}
POOLS = ["Acinar", "Alpha", "Beta", "Delta", "Ductal", "Gamma"]


def stats(path, col):
    a = ad.read_h5ad(path)
    X = sp.csr_matrix(a.layers["counts"] if "counts" in a.layers else a.X)  # in-house X is scaled
    lib = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(lib, 1)) @ X
    t = a.obs[col].astype(str).map(TYPES)
    mean, det = {}, {}
    for p in POOLS:
        m = (t == p).values
        mean[p] = np.asarray(X[m].mean(0)).ravel()
        det[p] = np.asarray((X[m] > 0).mean(0)).ravel()
        print(f"  {p}: {m.sum()} cells")
    return pd.DataFrame(mean, index=a.var_names), pd.DataFrame(det, index=a.var_names)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="/mnt/jinstore/JinLab04/dmp131/islet_atlas_loops/delta_gamma")
    p.add_argument("--min_lfc", type=float, default=0.5)
    p.add_argument("--min_det", type=float, default=0.1)
    p.add_argument("--top", type=int, default=50)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lfc, det = {}, {}
    for name, (path, col) in RNA.items():
        print(name)
        m, d = stats(path, col)
        lfc[name] = pd.DataFrame({t: np.log2((m[t] + 0.01) / (m.drop(columns=t).max(1) + 0.01)) for t in POOLS})
        det[name] = d
    genes = lfc["pancdb"].index.intersection(lfc["dropseq"].index)
    g = pd.read_csv(GTF38, sep="\t", comment="#", header=None, usecols=[0, 2, 3, 4, 6, 8],
                    names=["chrom", "feat", "start", "end", "strand", "attr"])
    g = g[(g.feat == "gene") & g.attr.str.contains('gene_type "protein_coding"|gene_biotype "protein_coding"')]
    g["gene"] = g.attr.str.extract(r'gene_name "([^"]+)"')[0]
    g["tss"] = np.where(g.strand == "+", g.start, g.end)
    g = g[g.chrom.str.match(r"^chr[0-9XY]+$")].drop_duplicates("gene").set_index("gene")
    rows = []
    for t in POOLS:
        df = pd.DataFrame({"type": t, "gene": genes,
                           "lfc_pancdb": lfc["pancdb"].loc[genes, t].values,
                           "lfc_dropseq": lfc["dropseq"].loc[genes, t].values,
                           "det_pancdb": det["pancdb"].loc[genes, t].values,
                           "det_dropseq": det["dropseq"].loc[genes, t].values})
        df["lfc_min"] = df[["lfc_pancdb", "lfc_dropseq"]].min(1)
        df = df[(df.lfc_min >= a.min_lfc) & (df.det_pancdb >= a.min_det) & (df.det_dropseq >= a.min_det)
                & df.gene.isin(g.index)]
        df = df.sort_values("lfc_min", ascending=False).head(a.top)
        df["rank"] = np.arange(1, len(df) + 1)
        df["chrom"], df["tss"] = g.loc[df.gene, "chrom"].values, g.loc[df.gene, "tss"].values
        rows.append(df)
        print(f"{t}: {len(df)} markers; top {', '.join(df.gene[:15])}")
    pd.concat(rows).to_csv(os.path.join(a.out, "markers.csv"), index=False)


if __name__ == "__main__":
    main()
