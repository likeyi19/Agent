"""JASPAR motif 匹配、GC 背景与 chromVAR 偏差均可单独使用。"""

import numpy as np
import pandas as pd
from ._r import native
from .regions import COORD, intervals


def _align(frame, names):
    # 同一组峰仅因写法或次序不同而变化时，按坐标对齐。
    if frame.index.equals(names) or isinstance(frame.index, pd.RangeIndex):
        return frame
    return frame.loc[_peak_order(frame.index, names)]


def _peak_order(index, names):
    if names.isin(index).all():
        return names
    peaks = intervals(names)
    return pd.Index(peaks.chrom + ":" + peaks.start.astype(str) + "-" + peaks.end.astype(str))


def matchMotifs(regions, reference, motifs, mode="matches", options=None):
    """motifmatchr 对 BED 区间匹配 JASPAR PFM。可返回稀疏匹配矩阵、得分及次数或位置表。"""
    data = intervals(regions)
    return native(
        "motifmatchr",
        "matchMotifs",
        options=options,
        tables={"peaks": data[COORD]},
        reference=reference,
        motifs=motifs,
        mode=mode,
    )


def calcBinnedMotifEnrR(sequences, bins, motifs, levels=None, options=None):
    """monaLisa 用 FASTA、同序分箱和 JASPAR 基序计算分箱富集。"""
    bins = pd.Series(bins).astype(str)
    return native(
        "monalisa",
        "calcBinnedMotifEnrR",
        options=options,
        tables={"bins": bins.to_frame("bin")},
        levels=list(map(str, levels)) if levels is not None else bins.unique().tolist(),
        sequences=sequences,
        motifs=motifs,
    )


def addGCBias(regions, reference):
    """chromVAR 用参考 FASTA 计算各峰 GC 偏倚，按区间顺序返回 bias。"""
    data = intervals(regions)
    return native("chromvar", "addGCBias", tables={"peaks": data[COORD]}, reference=reference)


def getBackgroundPeaks(adata, bias, layer=None, seed=None, options=None):
    """chromVAR 依据峰可及性和 GC 偏倚抽取背景峰，返回 R 的 1 基索引表。"""
    values = _align(bias, adata.var_names)["bias"] if isinstance(bias, pd.DataFrame) else bias
    return native(
        "chromvar",
        "getBackgroundPeaks",
        adata,
        layer,
        options,
        tables={"bias": pd.DataFrame({"bias": np.asarray(values)})},
        seed=seed,
    )


def computeDeviations(adata, matches, background_peaks, layer=None, options=None):
    """chromVAR 复用峰 × motif 匹配与背景，返回细胞 × motif 的 Z 分数和 deviations 层。"""
    from anndata import AnnData

    if isinstance(matches, AnnData):
        if not matches.obs_names.equals(adata.var_names):
            matches = matches[_peak_order(matches.obs_names, adata.var_names)]
        matrix, names = matches.X, matches.var_names
    else:
        matrix = _align(matches, adata.var_names) if isinstance(matches, pd.DataFrame) else matches
        names = matches.columns if isinstance(matches, pd.DataFrame) else range(matrix.shape[1])
    bg = background_peaks
    if (
        isinstance(bg, pd.DataFrame)
        and not isinstance(bg.index, pd.RangeIndex)
        and not bg.index.equals(adata.var_names)
    ):
        # 表中每个数也引用原来的行序。
        order = bg.index.get_indexer(adata.var_names)
        if (order < 0).any() or len(bg) != len(order):
            raise ValueError("Background indices refer to a different peak set")
        bg = np.argsort(order)[bg.to_numpy(dtype=int)[order] - 1] + 1
    return native(
        "chromvar",
        "computeDeviations",
        adata,
        layer,
        options,
        matrices={"matches": matrix},
        tables={"motifs": pd.DataFrame({"id": names}), "background": pd.DataFrame(bg)},
    )


def getTotalFragments(adata, layer=None, options=None):
    """chromVAR 计算总片段数。"""
    return native("chromvar", "getTotalFragments", adata, layer, options)


def getFragmentsPerPeak(adata, layer=None, options=None):
    """chromVAR 计算每个峰的片段数。"""
    return native("chromvar", "getFragmentsPerPeak", adata, layer, options)


def getFragmentsPerSample(adata, layer=None, options=None):
    """chromVAR 计算每个样本的片段数。"""
    return native("chromvar", "getFragmentsPerSample", adata, layer, options)


def computeExpectations(adata, layer=None, options=None):
    """chromVAR 计算每个峰的期望可及性。"""
    return native("chromvar", "computeExpectations", adata, layer, options)


def _deviations(function, adata, options, group=None):
    return native(
        "chromvar",
        function,
        adata,
        options=options,
        matrices={"dev": adata.layers["deviations"]},
        tables={"groups": adata.obs[[group]]} if group is not None else None,
    )


def computeVariability(adata, options=None):
    """chromVAR 基于已有偏差和 Z 分数计算 motif 变异度。"""
    return _deviations("computeVariability", adata, options)


def getSampleCorrelation(adata, options=None):
    """chromVAR 基于已有偏差和 Z 分数计算样本相关性。"""
    return _deviations("getSampleCorrelation", adata, options)


def getSampleDistance(adata, options=None):
    """chromVAR 基于已有偏差和 Z 分数计算样本距离。"""
    return _deviations("getSampleDistance", adata, options)


def differentialDeviations(adata, group, options=None):
    """chromVAR 基于已有偏差和 Z 分数比较各组偏差。"""
    return _deviations("differentialDeviations", adata, options, group)


def differentialVariability(adata, group, options=None):
    """chromVAR 基于已有偏差和 Z 分数比较各组变异度。"""
    return _deviations("differentialVariability", adata, options, group)
