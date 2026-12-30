"""ICTA 的局部 SnapATAC2 聚类、ASW 选参和 B-Q3-70 判定。"""

from inspect import signature
from itertools import combinations

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import snapatac2 as snap
from sklearn.metrics import silhouette_score

Q3_THRESHOLD = 0.70
RESOLUTIONS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0)


def _leiden(local, kwargs, knn, policy):
    """沿用原来的 ASW 评估样本。同一张图上比较候选值，不重新计算胜出分群。"""
    default = signature(snap.tl.leiden).parameters["resolution"].default
    evidence = dict(selected_value=kwargs.get("resolution", default), candidates=[])
    if "resolution" in kwargs or policy == "native_defaults":
        evidence["origin"] = "explicit" if "resolution" in kwargs else "native_default"
        return snap.tl.leiden(local, **kwargs), evidence
    key = knn.get("use_rep", "X_spectral")
    dims = knn.get("use_dims")
    # 2000 是旧版用于比较分辨率的抽样规模。聚类和注释使用全部细胞。
    sample = np.sort(np.random.default_rng(0).choice(local.n_obs, min(2000, local.n_obs), replace=False))
    values = local.obsm[key][sample]
    if dims is not None:
        values = values[:, :dims] if isinstance(dims, int) else values[:, dims]
    if knn.get("method") == "hora":
        values = values.astype(np.float32, copy=False)
    evidence.update(
        criterion="ASW",
        representation=key,
        dimensions=dims,
        metric="euclidean",
        evaluation_seed=0,
        sample_count=len(sample),
    )
    winner = fallback = None
    best = -np.inf
    if key != "X_umap" and values.shape[1] and np.isfinite(values).all():
        for resolution in RESOLUTIONS:
            labels = snap.tl.leiden(local, resolution=resolution, **kwargs)
            if resolution == default:
                fallback = labels
            selected = np.asarray(labels)[sample]
            count = len(pd.unique(selected))
            score = reason = None
            if pd.isna(selected).any() or np.any(selected.astype(str) == "-1"):
                reason = "unassigned"
            elif not 2 <= count < len(sample):
                reason = "undefined_label_count"
            else:
                try:
                    score = float(silhouette_score(values, selected, metric="euclidean"))
                    if not np.isfinite(score):
                        score, reason = None, "nonfinite_asw"
                except ValueError as error:
                    reason = str(error)
            evidence["candidates"].append(
                dict(value=resolution, asw=score, n_labels=count, undefined_reason=reason)
            )
            if score is not None and score > best:
                best, winner = score, labels
                evidence.update(origin="automatic", selected_value=resolution)
    if winner is not None:
        return winner, evidence
    if policy == "asw":
        raise ValueError("该分支未得到有效 ASW，无法满足明确指定的 ASW 选参。")
    evidence.update(origin="native_default", reason="ASW unavailable")
    return fallback if fallback is not None else snap.tl.leiden(local, **kwargs), evidence


def subdivide(adata, counts, positions, options, policy, progress, evidence_file, branch_id):
    """只提取当前分支的峰计数和所需表示，所有局部步骤共用这一个对象。"""
    local = ad.AnnData(
        counts[positions, :], obs=pd.DataFrame(index=adata.obs_names[positions]), var=adata.var.copy()
    )

    def params(key, inplace=True):
        return dict(options.get(key, {}), inplace=inplace)

    progress("select_features")
    snap.pp.select_features(local, **params("pp.select_features"))
    progress("spectral")
    snap.tl.spectral(local, **params("tl.spectral"))
    progress("knn")
    knn = params("pp.knn")
    key = knn.get("use_rep", "X_spectral")
    if key not in local.obsm:
        rep = adata.obsm[key]
        local.obsm[key] = rep.iloc[positions].to_numpy() if isinstance(rep, pd.DataFrame) else rep[positions]
    if knn.get("method", "kdtree") == "kdtree" and local.obsm[key].dtype == np.float32:
        local.obsm[key] = local.obsm[key].astype(np.float64)
    snap.pp.knn(local, **knn)
    progress("leiden")
    kwargs = params("tl.leiden", False)
    labels, selection = _leiden(local, kwargs, knn, policy)
    # 位置对应 hierarchy.json 的父群 positions，特征轴沿用 annotated.h5ad。
    # 一次写完当前分支。无需重复写出 X、全局图和全部特征名称。
    feature_stats = {k: local.var[k].to_numpy() for k in ("selected", "count") if k in local.var}
    with h5py.File(evidence_file, "a") as handle:
        ad.io.write_elem(
            handle,
            branch_id,
            dict(
                **feature_stats,
                cell_ids=local.obs_names.to_numpy(dtype=object),
                X_spectral=local.obsm["X_spectral"],
                spectral_eigenvalue=local.uns["spectral_eigenvalue"],
                distances=local.obsp["distances"],
                labels=np.asarray(labels, dtype=object),
            ),
            dataset_kwargs={"compression": "gzip"},
        )
    children, unassigned = {}, []
    for i, label in enumerate(labels):
        if str(label) == "-1":
            unassigned.append(i)
        else:
            children.setdefault(str(label), []).append(i)
    if len(children) == 1 and not unassigned:
        children.clear()
    return kwargs.get("key_added", "leiden"), children, unassigned, selection


def sibling_comparisons(children, scores):
    """A qualifying comparison supports both siblings using original D0 leaders."""
    comparisons, retained = [], set()
    for x, y in combinations(children, 2):
        a, b = (child["annotation"]["decision"]["original"] for child in (x, y))
        left = right = q3 = None
        if a and b and a["id"] != b["id"]:
            left = scores.preferences(x["positions"], a["id"], b["id"])
            right = scores.preferences(y["positions"], b["id"], a["id"])
            q3 = min(left["support"], right["support"])
        qualifies = q3 is not None and q3 >= Q3_THRESHOLD
        if qualifies:
            retained.update((x["cluster"], y["cluster"]))
        comparisons.append(
            dict(
                x=x["cluster"],
                y=y["cluster"],
                x_original=a,
                y_original=b,
                x_direction=left,
                y_direction=right,
                q3=q3,
                qualifies=qualifies,
            )
        )
    return comparisons, retained


def subdivision_outcome(children, residual, retained):
    if not children:
        return "no_candidate_subdivision"
    if not retained:
        return "no_supported_subdivision"
    return "partial_supported_subdivision" if residual else "supported_subdivision"
