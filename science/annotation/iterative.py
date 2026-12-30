"""以一次科研操作完成 ICTA。整个层次共享基因活性、候选签名与标准化尺度。"""

import json
from collections import deque
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import snapatac2 as snap
from scipy import sparse

from .reference import load_reference
from .scoring import DatasetScores
from .subdivision import Q3_THRESHOLD, sibling_comparisons, subdivide, subdivision_outcome


def read_annotation_progress(out_dir):
    """供界面按 operation 的 out_dir 读取。动态生成的分支只报告当前已知数量。"""
    path = Path(out_dir) / "annotation_progress.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(path, data):
    part = path.with_suffix(".json.part")
    with part.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, default=str)
    part.replace(path)


def _align(data, names):
    """已有矩阵可按细胞名重排或取子集，不允许把未匹配的细胞当成最后一行。"""
    if isinstance(data, snap.AnnData):
        data = data.to_memory()
    if data.obs_names.equals(names):
        return data
    positions = data.obs_names.get_indexer(names)
    if (positions < 0).any():
        raise ValueError("所选矩阵缺少待注释细胞，请按细胞 ID 对齐。")
    return data[positions, :]


def _gene_activity(source, counts, gene_anno, options):
    if gene_anno is None:
        raise ValueError("构建 Gene Activity 需要匹配组装的 gene_anno，也可传入已有 gene_activity。")
    fragments = "fragment_paired" in source.obsm or "fragment_single" in source.obsm
    params = dict(
        counting_strategy="paired-insertion",
        include_gene_body=True,
        upstream=2000,
        downstream=0,
        id_type="gene",
        use_x=not fragments,
    )
    params.update(options or {})
    # ICTA 需要独立的内存返回值，结果目录由运行时统一提供。
    params.update(inplace=False, file=None)
    if params["use_x"]:
        # SnapATAC2 GA-X 需要整数计数，保留原始矩阵上的浮点类型和内容。
        if counts is None:
            raise ValueError("GA-X 需要区域计数。也可提供片段或已有 Gene Activity。")
        matrix = sparse.csr_matrix(counts)
        if matrix.dtype.kind == "f":
            values = matrix.data
            with np.errstate(invalid="ignore"):
                converted = values.astype(np.uint32)
            if not np.array_equal(values, converted):
                raise ValueError("GA-X 需要可无损转换为 uint32 的峰计数，请指定原始计数矩阵。")
            matrix = sparse.csr_matrix((converted, matrix.indices, matrix.indptr), shape=matrix.shape)
        source = ad.AnnData(
            matrix,
            obs=pd.DataFrame(index=source.obs_names),
            var=pd.DataFrame(index=source.var_names),
            uns=dict(source.uns),
        )
    activity = snap.pp.make_gene_matrix(source, gene_anno, **params)
    return activity, dict(method="GA-X" if params["use_x"] else "GA-F", parameters=params)


def _tree(adata, counts, groupby, scores, maximum, options, policy, progress, root):
    labels = adata.obs[groupby]
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(str(label), []).append(i)
    progress("initial_scoring", level=1, discovered=len(groups))
    initial = {}
    for group, rows in groups.items():
        if group != "-1":
            progress("initial_scoring", cluster=group, branch_cells=len(rows), scored_groups=len(initial))
            initial[group] = scores.group(group, groupby, rows)
    progress("initial_scoring", scored_groups=len(initial))
    annotations = {"initial": dict(clusters=list(initial.values()), projection=scores.projection)}
    subdivisions = {}
    branches = []
    queue = deque()

    def add(parent, group, members, scored):
        # 分支序号按分群首次出现顺序分配，避免不同父群的同名子群冲突。
        branch = dict(
            branch_id=str(len(branches) + 1),
            parent=parent["branch_id"] if parent else None,
            level=parent["level"] + 1 if parent else 1,
            cluster=group,
            positions=members,
            n_cells=len(members),
            residual_positions=members,
            annotation_round=parent["branch_id"] if parent else "initial",
        )
        decision = scored["decision"] if scored else None
        branch["identity"] = decision["final"] if decision else None
        branch["resolution"] = decision["reason"] if decision else "unassigned"
        branches.append(branch)
        queue.append(branch)

    for label, members in groups.items():
        add(None, label, members, initial.get(label))

    peaks = (
        maximum > 1
        and counts is not None
        and adata.n_vars
        and adata.var_names.str.fullmatch(r".+:\d+-\d+").all()
    )
    while queue:
        branch = queue.popleft()
        branch_id = branch["branch_id"]
        rows = branch["positions"]
        progress(
            "branch",
            branch_id=branch_id,
            level=branch["level"],
            cluster=branch["cluster"],
            branch_cells=len(rows),
            processed=len(branches) - len(queue) - 1,
            discovered=len(branches),
        )
        if branch["cluster"] == "-1":
            branch["stopping_reason"] = "native_unassigned"
        elif branch["level"] >= maximum:
            branch["stopping_reason"] = "maximum_levels"
        elif not peaks:
            branch["stopping_reason"] = "peak_space_unavailable"
        else:
            column, candidates, unassigned, selection = subdivide(
                adata, counts, rows, options, policy, progress, root / "local_refinement.h5", branch_id
            )
            progress("child_scoring")
            children = []
            for group, local in candidates.items():
                members = [rows[i] for i in local]
                children.append(
                    dict(
                        cluster=group,
                        local_positions=local,
                        positions=members,
                        annotation=scores.group(group, column, members),
                    )
                )
            annotations[branch_id] = dict(clusters=[c["annotation"] for c in children])
            progress("sibling_comparison")
            comparisons, retained = sibling_comparisons(children, scores)
            kept = set()
            decisions = []
            for child in children:
                keep = child["cluster"] in retained
                decisions.append(
                    dict(cluster=child["cluster"], local_positions=child["local_positions"], retained=keep)
                )
                if keep:
                    kept.update(child["positions"])
                    add(branch, child["cluster"], child["positions"], child["annotation"])
            residual = [i for i in rows if i not in kept]
            branch["residual_positions"] = residual
            outcome = subdivision_outcome(children, residual, retained)
            branch["stopping_reason"] = outcome
            subdivisions[branch_id] = dict(
                outcome=outcome,
                selection=selection,
                children=decisions,
                comparisons=comparisons,
                unassigned_local_positions=unassigned,
            )
    progress(
        "results",
        branch_id=None,
        cluster=None,
        branch_cells=None,
        processed=len(branches),
        discovered=len(branches),
    )
    return branches, annotations, subdivisions


def _annotate(adata, hierarchy):
    """从父群到子群写入。未被保留的局部细胞仍使用其父群的注释。"""
    branches = hierarchy["branches"]
    n = adata.n_obs
    columns = {}
    for level in range(1, hierarchy["maximum_levels"] + 1):
        columns[f"cell_type_level_{level}"] = [None] * n
        columns[f"annotation_branch_level_{level}"] = [None] * n
    keys = (
        "cell_type_final",
        "cell_type_observed",
        "annotation_status",
        "annotation_depth",
        "annotation_branch_id",
        "annotation_resolution",
        "annotation_relation",
        "agcell_id",
        "cell_ontology_id",
        "cell_ontology_mapping",
    )
    columns.update({key: [None] * n for key in keys})
    for branch in branches:
        level = branch["level"]
        identity = branch["identity"] or {}
        label = identity.get("cell_name")
        status = "unassigned" if branch["cluster"] == "-1" else ("assigned" if identity else "unresolved")
        for i in branch["positions"]:
            columns[f"cell_type_level_{level}"][i] = label
            columns[f"annotation_branch_level_{level}"][i] = branch["branch_id"]
        values = (
            label or "Unknown",
            label,
            status,
            level,
            branch["branch_id"],
            branch["resolution"],
            "observed" if identity else "unresolved",
            identity.get("id"),
            identity.get("concept") or None,
            identity.get("mapping"),
        )
        for key, value in zip(keys, values):
            for i in branch["residual_positions"]:
                columns[key][i] = value
    result = adata.copy()
    # 再注释时只替换本方法上一次生成的层级列，避免旧的更深层标签残留。
    previous = adata.uns.get("agent_hierarchical_annotation", {})
    if previous and result.uns.pop("annotation_review", None) is not None:
        result.obs.drop(columns=["cell_type_report", "annotation_review_status", "cell_type_report_id"],
                        errors="ignore", inplace=True)
        result.uns.pop("annotation_evidence", None)
    for level in range(hierarchy["maximum_levels"] + 1, previous.get("maximum_levels", 0) + 1):
        result.obs.drop(
            columns=[f"cell_type_level_{level}", f"annotation_branch_level_{level}"],
            errors="ignore",
            inplace=True,
        )
    for key, values in columns.items():
        result.obs[key] = values if key == "annotation_depth" else pd.Categorical(values)
    result.uns["agent_hierarchical_annotation"] = portable_hierarchy(hierarchy)
    return result


def portable_hierarchy(hierarchy):
    """Ordinary AnnData metadata; full scientific evidence stays in JSON files."""
    rows = hierarchy["branches"]
    branches = pd.DataFrame(
        dict(
            parent_branch_id=[row["parent"] or "" for row in rows],
            level=np.asarray([row["level"] for row in rows], dtype=np.int64),
            n_cells=np.asarray([row["n_cells"] for row in rows], dtype=np.int64),
            n_residual_cells=np.asarray([len(row["residual_positions"]) for row in rows], dtype=np.int64),
            stopping_reason=[row["stopping_reason"] for row in rows],
        ),
        index=pd.Index([row["branch_id"] for row in rows], name="branch_id"),
    )
    return dict(
        maximum_levels=hierarchy["maximum_levels"],
        branches=branches,
        evidence_files=dict(
            hierarchy="hierarchy.json", annotations="annotations.json", subdivisions="subdivisions.json"
        ),
    )


def annotate_scATAC_cell_types(
    adata,
    groupby,
    marker_reference,
    species,
    out_dir,
    *,
    tissue=None,
    hgnc=None,
    gene_activity=None,
    gene_anno=None,
    activity_source=None,
    layer=None,
    maximum_levels=3,
    activity_kwargs=None,
    local_kwargs=None,
    parameter_selection=None,
    review=None,
):
    """从研究者指定的初始分群进行迭代注释。返回新的 AnnData，保留源矩阵和全局表示。"""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    state = dict(
        status="running",
        n_cells=adata.n_obs,
        maximum_levels=maximum_levels,
        level=0,
        processed=0,
        discovered=0,
    )

    def progress(phase, **changes):
        state.update(phase=phase, **changes)
        _write(root / "annotation_progress.json", state)

    progress("reference")
    try:
        if not isinstance(maximum_levels, int) or maximum_levels < 1:
            raise ValueError("初始分群为第 1 层，maximum_levels 至少为 1。")
        if isinstance(adata, snap.AnnData) or adata.isbacked:
            adata = adata.to_memory()
        if adata.obs[groupby].isna().any():
            raise ValueError(f"初始分群 {groupby} 有缺失值，请先选择需要注释的细胞或补充分群。")
        taxon, scope, reference = load_reference(marker_reference, species, tissue, approved_hgnc=hgnc)
        counts = adata.X if layer is None else adata.layers[layer]
        if gene_activity is None:
            progress("gene_activity")
            source = adata if activity_source is None else _align(activity_source, adata.obs_names)
            activity, construction = _gene_activity(
                source, counts if source is adata else source.X, gene_anno, activity_kwargs
            )
            activity = _align(activity, adata.obs_names)
            # 保留同一细胞的观测元信息，不将 obs 用作评分输入。
            if not adata.obs_names.is_unique or not activity.obs_names.is_unique:
                raise ValueError("基因活性和原数据需要唯一的细胞 ID。")
            activity.obs = adata.obs.copy()
            del source
            # 完成后即可独立下载或用于下一次注释，后续分支失败也保留该结果。
            completed = root / "completed"
            completed.mkdir(exist_ok=True)
            part = completed / "gene_activity.h5ad.part"
            activity.write_h5ad(part)
            part.replace(completed / "gene_activity.h5ad")
        else:
            activity = _align(gene_activity, adata.obs_names)
            construction = dict(method="reused")
        progress("scoring_setup")
        scores = DatasetScores(activity, reference, gene_anno)
        del reference, activity
        branches, annotations, subdivisions = _tree(
            adata,
            counts,
            groupby,
            scores,
            maximum_levels,
            local_kwargs or {},
            parameter_selection,
            progress,
            root,
        )
        hierarchy = dict(
            groupby=groupby,
            maximum_levels=maximum_levels,
            branches=branches,
            species=taxon,
            tissue=scope,
            specimen=tissue,
            method="S0-M4 / D3 Top-5 5% / B-Q3-70",
            q3_threshold=Q3_THRESHOLD,
            gene_activity=construction,
            layer=layer,
            local_kwargs=local_kwargs or {},
            parameter_selection=parameter_selection or "auto",
            cell_ids=adata.obs_names.tolist(),
        )
        if review is not None:
            scores.projection["candidate_names"] = {k: v.name for k, v in scores.mappings.items()}
            hierarchy["review"] = review
        _write(root / "hierarchy.json", hierarchy)
        _write(root / "annotations.json", annotations)
        _write(root / "subdivisions.json", subdivisions)
        del subdivisions
        if review is None:
            del scores
        result = _annotate(adata, hierarchy)
        if review is not None:
            from .review import _report, compare_branches

            names = scores.projection["candidate_names"]
            table = compare_branches(result, hierarchy, annotations, scores.activity, scores.coefficients,
                                     names, root, **review)
            table.to_csv(root / "annotation_review.csv", index=False)
            _report(result, {})
        del annotations
        if (root / "local_refinement.h5").exists():
            result.uns["agent_hierarchical_annotation"]["evidence_files"][
                "local_refinement"
            ] = "local_refinement.h5"
    except Exception as error:
        progress(state["phase"], status="failed", error=str(error))
        raise
    progress(
        "completed",
        status="completed",
        level=max(b["level"] for b in branches),
        assigned=int((result.obs["annotation_status"] == "assigned").sum()),
    )
    return result
