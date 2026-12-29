"""共享空间标签迁移与基于 Marker Reference 的迭代注释。"""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances_chunked

from .iterative import annotate_scATAC_cell_types, read_annotation_progress

__all__ = ["transfer_cell_labels", "annotate_scATAC_cell_types", "read_annotation_progress"]


def transfer_cell_labels(
    reference,
    query,
    label_column,
    use_rep,
    *,
    query_rep=None,
    n_neighbors=20,
    metric="euclidean",
    min_confidence=0.0,
):
    """边界距离相同时按参考集顺序选邻居，投票并列时保留未分配状态。"""
    if n_neighbors <= 0:
        raise ValueError("n_neighbors must be positive.")
    labels = reference.obs[label_column]
    if labels.isna().any():
        raise ValueError("Select labeled reference cells before transferring labels.")
    labels = labels.to_numpy()
    rows = []
    for block in pairwise_distances_chunked(
        query.obsm[query_rep or use_rep], reference.obsm[use_rep], metric=metric
    ):
        for distances in block:
            boundary = np.partition(distances, n_neighbors - 1)[n_neighbors - 1]
            closer = np.flatnonzero(distances < boundary)
            tied = np.flatnonzero(distances == boundary)
            indices = np.concatenate((closer, tied[: n_neighbors - len(closer)]))
            votes = Counter(labels[indices]).most_common()
            winner, count = votes[0]
            confidence = count / n_neighbors
            assigned = confidence >= min_confidence and (len(votes) == 1 or votes[1][1] < count)
            rows.append((winner if assigned else None, confidence, "assigned" if assigned else "unassigned"))
    return pd.DataFrame(rows, index=query.obs_names, columns=["predicted_cell_type", "confidence", "status"])
