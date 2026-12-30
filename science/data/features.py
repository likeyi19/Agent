"""对照两群在同一特征轴上的描述统计，必要时按样本等分层。"""

import json

import numpy as np
import pandas as pd
from scipy import sparse

from .background import Background, observation


def _select_features(var, features, hgnc):
    """先按原名选列，只有缺失时才查人类命名表。"""
    requested = pd.Index([features] if isinstance(features, str) else features).unique()
    if not len(requested):
        raise ValueError("请指定至少一个特征，或省略 features 比较全部。")
    cols = var.index.get_indexer(requested)
    missing = np.flatnonzero(cols < 0)
    if not len(missing):
        return requested, cols, None

    status = np.where(cols < 0, "missing", "exact").astype(object)
    if hgnc is not None:
        from ..annotation.reference import Vocabulary, approved_genes, resolve_axis
        from ..annotation.scoring import feature_ids

        vocab = Vocabulary(approved_genes(hgnc))
        ids = feature_ids(var)
        axis = resolve_axis(var.index, vocab, ids)
        for i in missing:
            name = str(requested[i])
            hits = vocab.match(name, (name,))
            if not hits:
                continue
            if len(hits) != 1:
                status[i] = "ambiguous"
                continue
            key = next(iter(hits))
            pos = axis.selected.get(key)
            if pos is None:
                if key in axis.competing:
                    status[i] = "ambiguous"
            elif len(vocab.match(var.index[pos], ids[pos])) != 1:
                status[i] = "ambiguous"
            else:
                cols[i], status[i] = pos, "hgnc"

    if (cols < 0).all():
        raise KeyError(f"没有可唯一匹配的特征：{dict(zip(requested, status))}")
    # 以真实列位置去重，防止新旧名称重复贡献同一份证据。
    requests, absent = {}, []
    for name, col, state in zip(requested, cols, status):
        if col < 0:
            absent.append(dict(requested_feature=name, feature_match=state))
        else:
            requests.setdefault(col, []).append(str(name))
    selected = list(requests)
    names = var.index.take(selected)
    matched = {name: items[0] if len(items) == 1 else json.dumps(items, ensure_ascii=False)
               for name, items in zip(names, requests.values())}
    return names, selected, (matched, absent)


def _with_matches(result, audit):
    if audit is None:
        return result
    matched, absent = audit
    result.insert(1, "requested_feature", result.feature.map(matched))
    result.insert(2, "feature_match", np.where(result.requested_feature == result.feature, "exact", "hgnc"))
    if absent:
        issues = pd.DataFrame(absent).assign(group=result.group.iloc[0], reference=result.reference.iloc[0])
        return pd.concat([result, issues], ignore_index=True)
    return result


_DIRECTION_COLUMNS = ("positive_strata", "negative_strata", "tied_strata", "unavailable_strata")


def _directions(group, reference):
    """仅忽略浮点舍入误差，无数据不算持平。"""
    valid = np.isfinite(group) & np.isfinite(reference)
    tied = valid & np.isclose(group, reference, rtol=1e-12, atol=0)
    return (valid & ~tied & (group > reference), valid & ~tied & (group < reference), tied, ~valid)


def compare_features(
    adata, groupby, group, reference=None, features=None, strata=None, layer=None, target_sum=None,
    match_on=None, n_neighbors=5, aggregate=False, hgnc=None
):
    """比较指定群与参照群。外部分组可以只覆盖待研究的细胞，按细胞名对齐。"""
    import scanpy as sc
    from anndata import AnnData

    labels = observation(adata, groupby).dropna()
    groups = group if isinstance(group, list) else [group]
    refs = [] if reference is None else reference if isinstance(reference, list) else [reference]
    if not groups or (reference is not None and not refs) or not set(groups).isdisjoint(refs):
        raise ValueError("目标和指定参照需非空且互不重叠。")
    missing = set(groups + refs).difference(labels.unique())
    if missing:
        raise ValueError(f"未找到分组 {missing}，请保留分组值的原始类型。")
    if refs:
        labels = labels[labels.isin(groups + refs)]
    target = labels.isin(groups).to_numpy(dtype=bool)
    # 表中保留多群的实际成员，避免 pandas 将列表展开为不同的行。
    if isinstance(group, list):
        group = json.dumps(group, ensure_ascii=False)
    if isinstance(reference, list):
        reference = json.dumps(reference, ensure_ascii=False)
    if not labels.index.is_unique or not adata.obs_names.is_unique:
        raise ValueError("比较需要唯一的细胞 ID。")
    if not adata.var_names.is_unique:
        raise ValueError("比较需要唯一的特征名。")
    rows = adata.obs_names.get_indexer(labels.index)
    if (rows < 0).any():
        raise ValueError("分组中的目标或参照细胞在矩阵中缺失。")

    names, cols, audit = adata.var_names, slice(None), None
    if features is not None:
        names, cols, audit = _select_features(adata.var, features, hgnc)
    bg = Background(adata, labels.index, strata, match_on, n_neighbors)
    part = adata[rows, cols if target_sum is None else slice(None)]
    matrix = part.X if layer is None else part.layers[layer]
    data = AnnData(X=matrix, obs=pd.DataFrame(index=labels.index))
    full_screen = aggregate and features is None
    raw_totals = None
    if target_sum is not None:
        if not np.isfinite(target_sum) or target_sum <= 0:
            raise ValueError("target_sum 必须是正数。")
        # 先用完整特征轴归一化，再只对要看的列取对数。
        if full_screen:
            raw_totals = np.asarray(matrix.sum(axis=1, dtype=float)).ravel()
        sc.pp.normalize_total(data, target_sum=target_sum)
        if features is not None:
            data = data[:, cols].copy()
        sc.pp.log1p(data)
    if aggregate:
        result = pd.DataFrame(dict(feature=names, group=group, reference=reference))
        stats, background = pooled_features(data.X, bg.pairs(target), target.sum(), stratified=strata is not None,
                                            raw_totals=raw_totals, full_screen=full_screen)
        result = _with_matches(result.assign(**stats), audit)
        background["transform"] = "input" if target_sum is None else "normalize_total + log1p"
        background["target_sum"] = float(target_sum) if target_sum is not None else None
        result.attrs["comparison_background"] = {k: None if pd.isna(v) else v for k, v in background.items()}
        return result

    compare = _matched if bg.ranks is not None else _unmatched
    result = compare(data, names, bg, target, group, reference)
    if strata is not None:
        # 两条路径都按层连续存放同序的特征，每层每个特征只计一次。
        flags = _directions(result.mean_group.to_numpy(), result.mean_reference.to_numpy())
        for key, values in zip(_DIRECTION_COLUMNS, flags):
            result[key] = np.tile(values.reshape(-1, len(names)).sum(axis=0), len(bg.levels))
    return _with_matches(result, audit)


def _unmatched(data, names, bg, target, group, reference):
    import scanpy as sc

    index = bg.levels
    bins = 2 * bg.codes + (~target).astype(int)
    data.obs["bin"] = bins
    summary = sc.get.aggregate(data, by="bin", func=["mean", "count_nonzero"])
    out = index.loc[index.index.repeat(len(names))].reset_index(drop=True).add_prefix("by_")
    out.insert(0, "feature", np.tile(names, len(index)))
    counts = np.bincount(bins, minlength=2 * len(index))
    for side, value, offset in (("group", group, 0), ("reference", reference, 1)):
        out[side] = value
        out[f"n_{side}"] = np.repeat(counts[offset::2], len(names))
    for metric, layer_key in (("mean", "mean"), ("fraction", "count_nonzero")):
        table = pd.DataFrame(summary.layers[layer_key], index=summary.obs["bin"].astype(int))
        values = table.reindex(range(len(counts))).to_numpy()
        if metric == "fraction":
            values = values / np.maximum(counts[:, None], 1)
        out[f"{metric}_group"] = values[::2].ravel()
        out[f"{metric}_reference"] = values[1::2].ravel()
        out[f"delta_{metric}"] = out[f"{metric}_group"] - out[f"{metric}_reference"]
    return out


def _metrics(matrix, rows, weights, detected=None):
    if not len(rows):
        return np.nan, np.nan
    values = matrix[rows]
    if sparse.issparse(values):
        values.sum_duplicates()
    active = values != 0 if detected is None else detected[rows]
    return weights @ values, weights @ active


def pooled_features(matrix, pairs, n_target, detected=None, *, stratified=False, raw_totals=None,
                    full_screen=False):
    """数值按可比层目标细胞数加权。方向逐层计数，缺一侧的层只计入不可比。"""
    totals = np.zeros((4, matrix.shape[1]), dtype=float)
    directions = np.zeros((len(_DIRECTION_COLUMNS), matrix.shape[1]), dtype=int)
    n_compared = strata = n_reference = 0
    diagnostics = []
    raw_group = raw_reference = 0.0
    if stratified:
        # 额外内存只随特征数增长。效应差按可比层等权，敏感性仍用原来的细胞数权重。
        equal = np.zeros((2, matrix.shape[1]))
        fractions = np.zeros_like(directions)
        largest = 0
        unique = False
    for _, g, r, weights, stats in pairs:
        if len(g):
            diagnostics.append(stats)
        if not len(g) or not len(r):
            directions[-1] += 1
            if stratified:
                fractions[-1] += 1
            continue
        mg, fg = _metrics(matrix, g, np.full(len(g), 1 / len(g)), detected)
        mr, fr = _metrics(matrix, r, weights, detected)
        if raw_totals is not None:
            raw_group += raw_totals[g].sum()
            raw_reference += len(g) * (weights @ raw_totals[r])
        totals += len(g) * np.array([mg, fg, mr, fr])
        directions += _directions(mg, mr)
        if stratified:
            delta = np.array([mg - mr, fg - fr])
            equal += delta
            fractions += _directions(fg, fr)
            if len(g) > largest:
                largest, largest_delta, unique = len(g), delta, True
            elif len(g) == largest:
                unique = False
        n_compared += len(g)
        n_reference += len(r)
        strata += 1
    if n_compared:
        totals /= n_compared
    else:
        totals[:] = np.nan
    mg, fg, mr, fr = totals
    background, _ = control_summary(diagnostics)
    if full_screen:
        # 总量取输入尺度。正比例缩放与 log1p 保留非零位置，沿用比较的匹配权重。
        for side, mean, fraction, total in (("group", mg, fg, raw_group), ("reference", mr, fr, raw_reference)):
            signal = total / n_compared if raw_totals is not None and n_compared else mean.sum()
            background[side + "_mean_total"] = float(signal) if np.isfinite(signal) else None
            background[side + "_mean_detected"] = float(fraction.sum()) if n_compared else None
    extra = {}
    if stratified:
        if strata:
            equal /= strata
        else:
            equal.fill(np.nan)
        # 无唯一最大可比层或去除后无数据时，不按行顺序任意选择一个样本。
        omitted = np.full_like(equal, np.nan)
        if strata > 1 and unique:
            omitted = (n_compared * np.array([mg - mr, fg - fr]) - largest * largest_delta) / (n_compared - largest)
        extra = dict(equal_delta_mean=equal[0], equal_delta_fraction=equal[1],
                     without_largest_delta_mean=omitted[0], without_largest_delta_fraction=omitted[1],
                     **{"fraction_" + k: v for k, v in zip(_DIRECTION_COLUMNS, fractions)})
        background["largest_comparable_n"] = largest
    # 特征统计保留分母。匹配诊断单独返回，不随特征轴展开。
    return dict(**extra,
                n_group=n_target, n_compared=n_compared, n_reference=n_reference,
                comparable_strata=strata, **dict(zip(_DIRECTION_COLUMNS, directions)), mean_group=mg,
                fraction_group=fg, mean_reference=mr, fraction_reference=fr,
                delta_mean=mg - mr, delta_fraction=fg - fr), background


def control_summary(stats):
    """最少对照和最大秩差针对可比层。目标最多的层即使没有对照也保留。"""
    largest = max(stats, key=lambda row: row["n_group"])
    usable = [r for r in stats if r["n_reference"]]
    return dict(min_n_group=min((r["n_group"] for r in usable), default=np.nan),
                min_effective_reference=min((r["effective_reference"] for r in usable), default=np.nan),
                max_rank_gap_after=max((r["rank_gap_after"] for r in usable if "rank_gap_after" in r),
                                       default=np.nan),
                largest_stratum_group=largest["n_group"],
                largest_stratum_reference=largest["n_reference"],
                largest_stratum_effective=largest["effective_reference"]), largest


def _matched(data, names, bg, target, group, reference):
    """权重用于均值和检出比例。避免将重复近邻展开到细胞矩阵。"""
    frames = []
    for i, g, r, weights, stats in bg.pairs(target):
        meta = {f"by_{k}": v for k, v in bg.levels.iloc[i].items()}
        result = pd.DataFrame(dict(feature=names, group=group, reference=reference, **meta, **stats))
        for key, rows, w in (("group", g, np.full(len(g), 1 / max(1, len(g)))), ("reference", r, weights)):
            result["mean_" + key], result["fraction_" + key] = _metrics(data.X, rows, w)
        for metric in ("mean", "fraction"):
            result["delta_" + metric] = result[metric + "_group"] - result[metric + "_reference"]
        frames.append(result)
    return pd.concat(frames, ignore_index=True)


def summarize_feature_contrasts(contrasts, n=5, metric="mean"):
    """每个比较按方向选取候选，标出样本分歧和权重敏感性。"""
    if metric not in ("mean", "fraction") or not isinstance(n, int) or n < 1:
        raise ValueError("metric 请选择 mean 或 fraction，n 为正整数。")
    frames = contrasts if isinstance(contrasts, (list, tuple)) else [contrasts]
    if not frames:
        raise ValueError("请提供 compare_features 的汇总表。")
    delta = "delta_" + metric
    selected = []
    backgrounds = {}
    for number, frame in enumerate(frames, 1):
        if "comparison_background" in frame.attrs:
            backgrounds[str(number)] = frame.attrs["comparison_background"]
        if "n_compared" not in frame:
            raise ValueError("请使用 compare_features 的 aggregate=true 汇总表。")
        # 分层时按等权差筛选。敏感性只作标记，不单独分配名额。
        effect = frame.get("equal_" + delta, frame[delta])
        # 不反转仍可能有同一比较下方向相反的层。单层不能判断跨层一致性。
        valid = frame.feature.notna() & np.isfinite(effect) & (effect != 0)
        if "equal_" + delta in frame:
            prefix = "fraction_" if metric == "fraction" else ""
            up = frame[prefix + "positive_strata"] > 0
            down = frame[prefix + "negative_strata"] > 0
            valid &= up | down
            mixed = up & down
            # 均为同向或持平时，减去最大层得到的舍入尾差不构成反转。
            reversal = mixed & ((effect * frame[delta] < 0) | (effect * frame["without_largest_" + delta] < 0))
            pattern = np.select([frame.comparable_strata < 2, reversal, mixed],
                                ["unassessed", "weight_reversal", "mixed"], default="no_opposite")
        else:
            pattern = np.full(len(frame), "unassessed", dtype=object)
        rank = effect.abs().where(valid).groupby(
            [frame.group, frame.reference, effect.gt(0)], sort=False, dropna=False
        ).rank(method="first", ascending=False)
        positions = np.flatnonzero(rank.to_numpy() <= n)
        rows = frame.iloc[positions].copy()
        rows.insert(0, "contrast", number)
        rows.insert(1, "direction", np.where(effect.iloc[positions] > 0, "higher", "lower"))
        rows.insert(2, "pattern", pattern[positions])
        rows.insert(3, "rank_" + metric, rank.iloc[positions].to_numpy(dtype=int))
        rows.sort_values(["rank_" + metric, "direction"], inplace=True)
        selected.append(rows)
    result = pd.concat(selected, ignore_index=True)
    if backgrounds:
        result.attrs["comparison_background"] = backgrounds if len(frames) > 1 else backgrounds["1"]
    return result
