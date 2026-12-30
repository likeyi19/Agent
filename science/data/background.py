"""按细胞 ID 对齐的分层和对照。样本内只用显式指定的技术变量。"""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def observation(adata, key):
    if isinstance(key, str):
        if key not in adata.obs:
            raise KeyError(f"当前特征矩阵的 obs 没有列 {key}。请核对列名，跨对象比较时按细胞 ID 引用来源 obs 列（Series）。")
        return adata.obs[key]
    return key


def columns(adata, cells, keys):
    frame = pd.DataFrame(index=cells)
    for key in (keys if isinstance(keys, (list, tuple)) else [keys] if keys is not None else []):
        values = observation(adata, key)
        if hasattr(values, "obs_names"):
            # 只在明确提供计数对象时计算行和，不推测矩阵单位。
            values = pd.Series(np.asarray(values.X.sum(axis=1)).ravel(), index=values.obs_names,
                               name="total_counts")
        name = values.name or f"stratum_{len(frame.columns) + 1}"
        if name in frame or not values.index.is_unique:
            raise ValueError("分层或匹配变量的名称和细胞 ID 需唯一。")
        frame[name] = values.reindex(cells)
    if frame.isna().any().any():
        raise ValueError("对照变量缺少对应细胞或含缺失值，请先明确缺失值的处理方式。")
    return frame


class Background:
    """同层群外近邻可重复使用，按被选次数计权，保留实际对照数和有效样本量。"""

    def __init__(self, adata, cells, strata, match_on, n_neighbors):
        frame = columns(adata, cells, strata)
        if frame.empty:
            self.codes = np.zeros(len(cells), dtype=int)
            self.levels = pd.DataFrame(index=[0])
        else:
            self.codes, groups = pd.factorize(pd.MultiIndex.from_frame(frame))
            self.levels = groups.to_frame(index=False, name=list(frame.columns))
        self.rows = list(pd.Series(self.codes).groupby(self.codes, sort=False).indices.values())
        self.k = n_neighbors
        cov = columns(adata, cells, match_on)
        self.ranks = None
        if not cov.empty:
            if not isinstance(n_neighbors, int) or n_neighbors < 1:
                raise ValueError("匹配近邻数应为正整数。")
            cov = cov.apply(pd.to_numeric)
            if not np.isfinite(cov.to_numpy(dtype=float)).all():
                raise ValueError("匹配变量需要有限数值。")
            self.ranks = cov.groupby(self.codes).rank(pct=True).to_numpy(dtype=float)

    def pairs(self, target):
        for level, rows in enumerate(self.rows):
            group = rows[target[rows]]
            pool = rows[~target[rows]]
            ref = pool
            weights = np.full(len(pool), 1 / max(1, len(pool)))
            stats = dict(n_group=len(group), n_pool=len(pool))
            if len(group) and len(pool) and self.ranks is not None:
                x, y = self.ranks[group], self.ranks[pool]
                before = y.mean(axis=0)
                if len(pool) > self.k and np.ptp(y, axis=0).any():
                    model = NearestNeighbors(n_neighbors=self.k, algorithm="kd_tree").fit(y)
                    chosen = model.kneighbors(x, return_distance=False)
                    used, counts = np.unique(chosen, return_counts=True)
                    ref = pool[used]
                    weights = counts / counts.sum()
                    y = y[used]
                stats.update(rank_gap_before=np.abs(x.mean(axis=0) - before).max(),
                             rank_gap_after=np.abs(x.mean(axis=0) - weights @ y).max())
            stats.update(n_reference=len(ref), effective_reference=1 / (weights @ weights) if len(ref) else 0)
            yield level, group, ref, weights, stats
