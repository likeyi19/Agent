"""降维结果诊断及指定目标簇数的分辨率搜索。"""

import anndata as ad
import numpy as np
import pandas as pd

from .background import columns


def embedding_correlations(adata, use_rep, covariates, sample_key=None):
    """批量汇总降维坐标与技术指标的整体、样本内 Spearman 相关。"""
    import episcanpy as epi

    cells = adata.obs_names
    cov = columns(adata, cells, covariates).apply(pd.to_numeric)
    rep = np.asarray(adata.obsm[use_rep])
    if cov.empty or rep.ndim != 2 or not rep.shape[1]:
        raise ValueError("请提供非空的二维稠密坐标和数值指标。")
    if not np.isfinite(rep).all() or not np.isfinite(cov.to_numpy(dtype=float)).all():
        raise ValueError("降维坐标和指标需要有限数值。")
    tables = []

    def summarize(coords, metrics, sample=None):
        # 原生调用覆盖 uns，只给它当前层的坐标和指标，保留原对象。
        view = ad.AnnData(obs=metrics, obsm={"coords": coords})
        for name in metrics:
            epi.pp.correlation_component(view, name, use_rep="coords", method="spearman", show=False)
            tables.append(pd.DataFrame(dict(sample=sample, n=len(metrics), covariate=name,
                                            component=np.arange(1, coords.shape[1] + 1),
                                            rho=view.uns["correlation_components"]["correlation"])))

    summarize(rep, cov)
    if sample_key is not None:
        sample = columns(adata, cells, sample_key).iloc[:, 0]
        for key, rows in cov.groupby(sample, observed=True, sort=False).indices.items():
            summarize(rep[rows], cov.iloc[rows], key)
    return pd.concat(tables, ignore_index=True)


def search_leiden_resolution(
    adata, target_cluster_count, *, neighbors_key=None, seed=0, resolutions=None, subdivisions=50, options=None,
    inplace=False, key_added=None
):
    import scanpy as sc

    key = adata.uns[neighbors_key]["connectivities_key"] if neighbors_key else "connectivities"
    graph = adata.obsp[key]
    view = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names))
    params = dict(flavor="leidenalg", random_state=seed) | (options or {})
    if key_added is not None:
        params["key_added"] = key_added
    trials = []

    def search():
        previous = None
        grid = np.arange(1, 161) / 20 if resolutions is None else resolutions
        for value in grid:
            yield value
            observed = trials[-1]["n_clusters"]
            if previous and (previous[1] - target_cluster_count) * (observed - target_cluster_count) < 0:
                yield from np.linspace(previous[0], value, subdivisions + 1)[1:-1]
            previous = value, observed

    for resolution in search():
        sc.tl.leiden(view, adjacency=graph, resolution=float(resolution), **params)
        labels = view.obs[params.get("key_added", "leiden")]
        count = int(labels.nunique())
        trials.append(dict(resolution=float(resolution), n_clusters=count))
        if count == target_cluster_count:
            result = dict(matched=trials[-1], trials=pd.DataFrame(trials))
            if inplace:
                name = params.get("key_added", "leiden")
                adata.obs[name] = labels
                if name in view.uns:
                    adata.uns[name] = view.uns[name]
                adata.uns.pop(name + "_colors", None)
            else:
                result["labels"] = labels.to_frame()
            return result
    return dict(matched=False, trials=pd.DataFrame(trials))
