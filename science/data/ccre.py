"""按目标 BED 的行序构建 cCRE 矩阵。"""

import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def _vocabulary(vocabulary):
    target = pd.read_csv(
        vocabulary,
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["chrom", "start", "end"],
        dtype={"chrom": str},
    )
    names = pd.Index(target.chrom + ":" + target.start.astype(str) + "-" + target.end.astype(str))
    if not names.is_unique:
        raise ValueError("Model vocabulary contains duplicate intervals")
    return target, names


def prepare_ccre_matrix(adata, vocabulary, *, layer=None, coordinate_columns=None, one_based=False):
    """已对齐时复用矩阵，其余情况先尝试重排，再按区间重叠汇总。"""
    data = adata if layer is None else ad.AnnData(adata.layers[layer], obs=adata.obs, var=adata.var)
    target, names = _vocabulary(vocabulary)
    if coordinate_columns is None and not one_based:
        if data.var_names.equals(names):
            return data
        if data.n_vars == len(names) and data.var_names.is_unique:
            order = data.var_names.get_indexer(names)
            if (order >= 0).all():
                return data[:, order]
    if coordinate_columns:
        peaks = data.var[list(coordinate_columns)].copy()
        peaks.columns = target.columns
    else:
        peaks = data.var_names.to_series().str.extract(r"^(.+)[:_-](\d+)[_-](\d+)$")
        peaks.columns = target.columns
    peaks["start"] = peaks.start.astype("int64") - int(one_based)
    peaks["end"] = peaks.end.astype("int64")
    if len(peaks) == len(names):
        axis = pd.Index(peaks.chrom.astype(str) + ":" + peaks.start.astype(str) + "-" + peaks.end.astype(str))
        if axis.is_unique:
            order = axis.get_indexer(names)
            if (order >= 0).all():
                return ad.AnnData(data.X[:, order], obs=data.obs, var=pd.DataFrame(index=names))
    with tempfile.TemporaryDirectory(prefix="peak-ccre-") as temp:
        root = Path(temp)
        peaks.assign(position=np.arange(len(peaks))).to_csv(
            root / "peaks.bed", sep="\t", index=False, header=False
        )
        target.assign(position=np.arange(len(target))).to_csv(
            root / "targets.bed", sep="\t", index=False, header=False
        )
        pairs = root / "overlaps.tsv"
        with pairs.open("wb") as output:
            subprocess.run(
                [
                    "bedtools",
                    "intersect",
                    "-wa",
                    "-wb",
                    "-a",
                    str(root / "peaks.bed"),
                    "-b",
                    str(root / "targets.bed"),
                ],
                stdout=output,
                check=True,
            )
        if pairs.stat().st_size:
            rows, cols = np.loadtxt(pairs, usecols=(3, 7), dtype=np.int64, ndmin=2).T
        else:
            rows = cols = np.empty(0, dtype=np.int64)
    # Integral accumulation must not overflow the source count storage (often uint8).
    dtype = np.result_type(data.X.dtype, np.int64)
    overlap = sparse.csr_matrix(
        (np.ones(len(rows), dtype=dtype), (rows, cols)), shape=(data.n_vars, len(target))
    )
    matrix = sparse.csr_matrix(data.X) @ overlap
    return ad.AnnData(
        matrix, obs=data.obs, var=pd.DataFrame(index=names), uns={"matrix_semantics": "summed_peak_signal"}
    )
