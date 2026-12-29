"""AnnData 数据操作。索引、分配和写入彼此独立，文件由 runtime 处理。"""

from fractions import Fraction

from .ccre import prepare_ccre_matrix

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def _indexer(index, selection):
    if selection is None:
        return slice(None)
    if isinstance(selection, pd.Series) and pd.api.types.is_bool_dtype(selection):
        # AnnData 按位置解释布尔数组，不能静默丢掉不匹配的细胞标签。
        if not selection.index.equals(index):
            if not index.isin(selection.index).all():
                raise ValueError("布尔掩码与目标索引不对应，请先对齐。")
            selection = selection.reindex(index)
        return selection.to_numpy(dtype=bool, na_value=False)
    return selection


def subset_anndata(adata, obs=None, var=None):
    """按细胞和特征取独立子集，关联矩阵由 AnnData 同步切片。"""
    rows = _indexer(adata.obs_names, obs)
    cols = _indexer(adata.var_names, var)
    return adata[rows, cols].copy()


def set_anndata_field(adata, field, value, key=None):
    """将已准备好的数据写入指定成员，沿用原生列赋值和维度检查。"""
    if isinstance(value, list) and field in ("X", "obsm", "varm", "obsp", "varp", "layers"):
        value = np.asarray(value)
    if field not in ("X", "raw", "obs", "var", "obsm", "varm", "obsp", "varp", "layers", "uns"):
        raise ValueError(f"未知的 AnnData 成员 {field}")
    if key is not None:
        if field in ("X", "raw"):
            raise ValueError(f"{field} 只能整体赋值。")
        getattr(adata, field)[key] = value
        return
    if field in ("obs", "var") and not value.index.equals(getattr(adata, field).index):
        raise ValueError(f"整表写入前请按原 {field} 索引对齐，避免更改矩阵对应的名称。")
    setattr(adata, field, value)


def _sizes(total, proportions, counts):
    """比例按最大余数法分配，同余数按原顺序。"""
    if (proportions is None) == (counts is None):
        raise ValueError("随机分配需要提供 proportions 或 counts，二选一。")
    if proportions is not None:
        weights = [Fraction(str(x).removesuffix("%")) / (100 if str(x).endswith("%") else 1)
                   for x in proportions]
        if len(weights) < 2 or min(weights) <= 0:
            raise ValueError("至少需要两个正权重。")
        unit = total / sum(weights)
        exact = [w * unit for w in weights]
        sizes = [int(x) for x in exact]
        order = sorted(range(len(sizes)), key=lambda i: exact[i] - sizes[i], reverse=True)
        for i in order[:total - sum(sizes)]:
            sizes[i] += 1
    else:
        sizes = [None if n == "remainder" else n for n in counts]
        if sizes.count(None) > 1 or any(type(n) is not int for n in sizes if n is not None):
            raise ValueError("counts 使用整数，最多留一项作为余数。")
        if None in sizes:
            sizes[sizes.index(None)] = total - sum(n for n in sizes if n is not None)
    if len(sizes) < 2 or min(sizes) <= 0 or sum(sizes) != total:
        raise ValueError(f"各子集须非空并合计覆盖全部 {total} 个分配单位。")
    return sizes


def _label(value):
    value = value.item() if isinstance(value, np.generic) else value
    return type(value), value


def _group_parts(codes, levels, groups):
    """一次按原行序汇集各组，显式分组允许一项用 null 表示其余组。"""
    if groups is None:
        assigned = codes
    else:
        if len(groups) < 2 or groups.count(None) > 1:
            raise ValueError("请指定至少两个子集，最多一个子集接收剩余组。")
        unused = {_label(x): i for i, x in enumerate(levels)}
        targets = np.full(len(levels), groups.index(None) if None in groups else -1)
        for i, values in enumerate(groups):
            if values is None:
                continue
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError("各子集需要非空的分组列表。")
            for value in values:
                j = unused.pop(_label(value), None)
                if j is None:
                    raise ValueError(f"分组不存在或重复分配：{value!r}")
                targets[j] = i
        if unused and None not in groups:
            raise ValueError("有分组未分配。")
        if not unused and None in groups:
            raise ValueError("没有剩余组可分配。")
        assigned = targets[codes]
    return np.split(np.argsort(assigned, kind="stable"), np.cumsum(np.bincount(assigned))[:-1])


def split_anndata(adata, method="random", field=None, proportions=None, counts=None,
                  names=None, seed=None, groups=None, n_subsets=None):
    """完整分割观测轴，返回独立子集及按原始位置记录的分配表。"""
    if method not in ("random", "stratified", "groupwise"):
        raise ValueError("method 应为 random、stratified 或 groupwise。")
    whole = method == "groupwise"
    codes = levels = None
    if method != "random":
        if field is None:
            raise ValueError("分层或整组拆分需要指定 obs 列。")
        codes, levels = pd.factorize(adata.obs[field], sort=False)
        if not len(levels) or (codes < 0).any():
            raise ValueError(f"{field} 为空或含缺失值，请先筛选或补齐标签。")
    elif field is not None:
        raise ValueError("按列分层用 stratified，保持整组用 groupwise。")

    if whole and counts is None and proportions is None:
        parts = _group_parts(codes, levels, groups)
    else:
        if groups is not None:
            raise ValueError("显式 groups 仅用于不指定随机分配大小的 groupwise。")
        sizes = _sizes(len(levels) if whole else adata.n_obs, proportions, counts)
        rng = np.random.RandomState(42 if seed is None else seed)
        remaining = np.arange(adata.n_obs)
        parts = []
        for size in sizes[:-1]:
            if whole:
                split = GroupShuffleSplit(n_splits=1, train_size=size, random_state=rng)
                a, b = next(split.split(remaining, groups=codes[remaining]))
                chosen, remaining = remaining[a], remaining[b]
            else:
                chosen, remaining = train_test_split(
                    remaining, train_size=size, random_state=rng,
                    stratify=codes[remaining] if codes is not None else None,
                )
            parts.append(np.sort(chosen))
        parts.append(np.sort(remaining))

    n = len(parts)
    if n_subsets is not None and n_subsets != n:
        raise ValueError(f"请求 {n_subsets} 个子集，实际得到 {n} 个。")
    if names is None:
        names = [f"Subset {i + 1}" for i in range(n)]
    if (len(names) != n or any(not isinstance(s, str) or not s.strip() for s in names)
            or len(set(names)) != n):
        raise ValueError(f"需要 {n} 个不同的非空子集名称。")

    membership = np.empty(adata.n_obs, dtype=int)
    subsets = {}
    for i, (name, rows) in enumerate(zip(names, parts)):
        membership[rows] = i
        subsets[name] = subset_anndata(adata, obs=rows)
    assignments = pd.DataFrame({
        "position": np.arange(adata.n_obs),
        "cell_id": adata.obs_names,
        "subset_ordinal": membership + 1,
        "subset_name": pd.Categorical.from_codes(membership, names, ordered=True),
    })
    if field is not None:
        assignments["label"] = adata.obs[field].array
    return {"subsets": subsets, "assignments": assignments}


from .targets import resolve_ccre_targets
from .response import combine_response_embeddings
