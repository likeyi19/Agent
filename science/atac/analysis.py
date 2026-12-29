"""Signac、edgeR、ArchR 与 Cicero 的独立原生入口。"""

import numpy as np
import pandas as pd

from ._r import native


def RunTFIDF(adata, layer=None, options=None):
    """Signac TF-IDF 变换。"""
    return native("signac", "RunTFIDF", adata, layer, options)


def BinarizeCounts(adata, layer=None, options=None):
    """Signac 计数二值化。"""
    return native("signac", "BinarizeCounts", adata, layer, options)


def FindTopFeatures(adata, layer=None, options=None):
    """Signac 计算特征总量与分位数。"""
    return native("signac", "FindTopFeatures", adata, layer, options)


def RunSVD(adata, layer=None, options=None):
    """Signac SVD 降维，返回 embeddings、loadings 与 stdev。"""
    return native("signac", "RunSVD", adata, layer, options)


def _pairwise(fn, adata, layer, second, options):
    if second is None:
        return native("signac", fn, adata, layer, options)
    if not second.var_names.equals(adata.var_names):
        second = second[:, adata.var_names]
    return native(
        "signac",
        fn,
        adata,
        layer,
        options,
        matrices={"second": second.X if layer is None else second.layers[layer]},
        tables={"other_cells": pd.DataFrame({"id": second.obs_names})},
    )


def Jaccard(adata, layer=None, second=None, options=None):
    """Signac Jaccard 相似度。"""
    return _pairwise("Jaccard", adata, layer, second, options)


def corSparse(adata, layer=None, second=None, options=None):
    """Signac 稀疏相关性。"""
    return _pairwise("corSparse", adata, layer, second, options)


def edger_ql(
    adata,
    condition,
    case,
    reference_group,
    layer=None,
    covariates=None,
    filter_options=None,
    normalization="TMM",
    options=None,
):
    """edgeR v4 准似然差异分析。输入每行一个样本的伪 bulk 原始计数，logFC 为 case 对 reference_group。"""
    labels = adata.obs[condition].astype(str)
    selected = labels.isin([str(case), str(reference_group)])
    design = adata.obs.loc[selected, list(covariates or [])].copy()
    categorical = [i + 1 for i, c in enumerate(design) if not pd.api.types.is_numeric_dtype(design[c])]
    design.columns = [f"v{i}" for i in range(len(design.columns))]
    design["condition"] = labels[selected]
    return native(
        "edger",
        "glmQLFTest",
        adata[selected],
        layer,
        options,
        tables={"design": design},
        case=str(case),
        reference=str(reference_group),
        categorical=categorical,
        filter_options=filter_options,
        normalization=normalization,
    )


def createArrowFiles(fragments, samples, genome, out_dir, options=None):
    """ArchR 从 fragments 或 BAM 创建独立 Arrow 文件，使用所选基因组注释。"""
    return native(
        "archr",
        "createArrowFiles",
        options=options,
        files=fragments,
        samples=samples,
        genome=genome,
        dest=out_dir,
    )


def ArchRProject(arrows, genome, out_dir, options=None):
    """ArchR 创建项目并保存项目文件及细胞表，复用现有 Arrow 文件。"""
    return native("archr", "ArchRProject", options=options, files=arrows, genome=genome, dest=out_dir)


def getAvailableMatrices(arrows, genome, options=None):
    """查询 ArchR Arrow 集合的可用矩阵。"""
    return native("archr", "getAvailableMatrices", options=options, files=arrows, genome=genome)


def getMatrixFromProject(arrows, genome, matrix_name, options=None):
    """ArchR 从已有 Arrow 读取指定矩阵和注释，转成细胞 × 特征 AnnData。"""
    return native(
        "archr", "getMatrixFromProject", options=options, files=arrows, genome=genome, matrix_name=matrix_name
    )


def make_cicero_cds(adata, coordinates, layer=None, seed=None, options=None):
    """Cicero 根据细胞低维坐标聚合峰计数，返回可继续使用的聚合 AnnData。"""
    xy = adata.obsm[coordinates] if isinstance(coordinates, str) else coordinates
    if isinstance(xy, pd.DataFrame):
        xy = xy.loc[adata.obs_names]
    return native(
        "cicero",
        "make_cicero_cds",
        adata,
        layer,
        options,
        tables={"coordinates": pd.DataFrame(np.asarray(xy))},
        seed=seed,
    )


def _cicero(function, adata, sizes, seed, options):
    obs = adata.obs.filter(items=["Size_Factor"])
    return native(
        "cicero",
        function,
        adata,
        options=options,
        tables={"cells_meta": obs} if len(obs.columns) else None,
        sizes=sizes,
        seed=seed,
    )


def run_cicero(adata, sizes, seed=None, options=None):
    """Cicero 从聚合数据估计共可及性，返回 Peak1、Peak2、coaccess。"""
    return _cicero("run_cicero", adata, sizes, seed, options)


def estimate_distance_parameter(adata, sizes, seed=None, options=None):
    """Cicero 在已有聚合数据上估计距离惩罚参数。"""
    return _cicero("estimate_distance_parameter", adata, sizes, seed, options)


def generate_ccans(connections, options=None):
    """Cicero 从峰对共可及性表识别 CCAN 社区。"""
    return native("cicero", "generate_ccans", tables={"input": connections}, options=options)


def find_overlapping_ccans(membership, options=None):
    """Cicero 从 Peak、CCAN 成员表寻找重叠社区。"""
    return native("cicero", "find_overlapping_ccans", tables={"input": membership}, options=options)
