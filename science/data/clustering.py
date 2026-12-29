"""只在指定目标簇数时搜索，常规聚类直接用 Scanpy。"""

import anndata as ad
import numpy as np
import pandas as pd


def search_leiden_resolution(
    adata, target_cluster_count, *, neighbors_key=None, seed=0, resolutions=None, subdivisions=50, options=None
):
    import scanpy as sc

    key = adata.uns[neighbors_key]["connectivities_key"] if neighbors_key else "connectivities"
    graph = adata.obsp[key]
    view = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names))
    params = dict(flavor="leidenalg", random_state=seed) | (options or {})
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
            return dict(labels=labels.to_frame(), matched=trials[-1], trials=pd.DataFrame(trials))
    return dict(matched=False, trials=pd.DataFrame(trials))
