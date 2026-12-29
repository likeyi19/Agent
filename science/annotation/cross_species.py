"""旧版跨物种单向表决。全群中心化后只在有标签的参考细胞中检索。"""

from collections import Counter
import numpy as np
import pandas as pd


def centered_unit(values):
    from sklearn.preprocessing import normalize

    values = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(normalize(values - values.mean(axis=0), copy=False), dtype=np.float32)


def labeled_positions(labels):
    return np.flatnonzero([pd.notna(v) and bool(str(v).strip()) for v in labels])


def vote_neighbors(x, y, labels, k):
    """Exact inner product on centered unit vectors. Equal votes follow the nearest supporter."""
    import faiss

    if type(k) is not int or k < 1:
        raise ValueError("Choose a positive integer K.")
    positions = labeled_positions(labels)
    if not len(positions):
        raise ValueError("The selected reference column has no usable labels.")
    labels = np.asarray(labels)
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x[positions])
    effective = min(k, index.ntotal)
    scores, indices = index.search(y, effective)
    neighbors = positions[indices]
    predictions, agreement = [], []
    for i in range(len(y)):
        order = np.lexsort((neighbors[i], -scores[i]))
        neighbors[i], scores[i] = neighbors[i, order], scores[i, order]
        votes = Counter(labels[neighbors[i]])
        winner = max(votes, key=votes.get)
        predictions.append(str(winner))
        agreement.append(votes[winner] / effective)
    return predictions, agreement, neighbors, scores, len(positions)


def transfer_cross_species_cell_labels(
    reference, query, label_column, *, use_rep="X_epizoo", query_rep=None, n_neighbors=20
):
    labels = reference.obs[label_column].to_numpy()
    prediction, agreement, indices, scores, usable = vote_neighbors(
        centered_unit(reference.obsm[use_rep]),
        centered_unit(query.obsm[query_rep or use_rep]),
        labels,
        n_neighbors,
    )
    k = indices.shape[1]
    result = pd.DataFrame(
        dict(epizoo_prediction=prediction, epizoo_neighbor_agreement=agreement), index=query.obs_names
    )
    neighbors = pd.DataFrame(
        dict(
            query_cell=np.repeat(query.obs_names.to_numpy(), k),
            rank=np.tile(np.arange(1, k + 1), query.n_obs),
            reference_cell=reference.obs_names.to_numpy()[indices.ravel()],
            reference_label=labels[indices.ravel()],
            cosine_similarity=scores.ravel(),
        )
    )
    return dict(
        predictions=result,
        neighbors=neighbors,
        summary=dict(
            reference_cells=len(labels),
            usable_labeled_reference_cells=usable,
            query_cells=len(prediction),
            effective_k=k,
        ),
    )


def project_umap(adata, use_rep, *, key_added="X_umap", seed=0, options=None):
    """直接在选中的表示上调用 umap-learn，保存同一次投影用于多种着色。"""
    from umap import UMAP

    params = dict(n_neighbors=min(15, adata.n_obs - 1), init="random", random_state=seed)
    adata.obsm[key_added] = UMAP(**(params | (options or {}))).fit_transform(adata.obsm[use_rep])
