"""对完整预测轴分块计算原生 Pearson 相关性。"""

import numpy as np
import pandas as pd
from scipy import sparse

from .knockout import analyze_knockout_state_shift, evaluate_ccre_knockout
from .response import (
    _blocks,
    _dense,
    prediction,
    summarize_response,
    evaluate_osp_response,
    evaluate_pt_response,
)


def evaluate_imputation(predicted, reference, *, layer=None, label_column=None):
    """reference 为与预测同量纲的实测值。按预测的行列身份取参考子集。"""
    from epizoo.metrics.correlations import rowwise_pearson, summarize_correlations

    with prediction(predicted) as data:
        aligned = reference[data.obs_names, data.var_names]
        actual = aligned.X if layer is None else aligned.layers[layer]
        estimated = data.X
        n, m = data.shape
        cells = np.empty(n, dtype=np.float32)
        features = np.empty(m, dtype=np.float32)
        metrics = dict(cell_corr=cells, feature_corr=features)
        groups = [(None, range(n))]
        if label_column:
            labels = aligned.obs[label_column]
            grouped = metrics["cell_type_corr"] = np.full(n, np.nan, dtype=np.float32)
            groups = labels.groupby(labels, observed=True, dropna=False, sort=False).indices.items()
        for label, indices in groups:
            # 每组只保留一条参考均值曲线，不构建群数 × 全部特征的稠密矩阵。
            mean = None
            if label_column and pd.notna(label):
                mean = np.asarray(actual[indices].mean(axis=0)).ravel()
            for rows in _blocks(len(indices), m):
                idx = indices[rows] if label_column else rows
                pred = _dense(estimated[idx])
                cells[idx] = rowwise_pearson(_dense(actual[idx]), pred)
                if mean is not None:
                    grouped[idx] = rowwise_pearson(pred, np.broadcast_to(mean, pred.shape))
        if sparse.issparse(actual):
            actual = actual.tocsc()
        for cols in _blocks(m, n):
            features[cols] = rowwise_pearson(_dense(actual[:, cols]).T, _dense(estimated[:, cols]).T)
        return dict(
            cells=pd.DataFrame(
                {k: v for k, v in metrics.items() if k != "feature_corr"}, index=data.obs_names
            ),
            features=pd.DataFrame({"feature_corr": features}, index=data.var_names),
            summary=summarize_correlations(metrics),
        )
