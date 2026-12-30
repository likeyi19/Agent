"""在冻结的 ICTA 投影上复核最终成员。比较结果不参与原评分和分群。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import set_anndata_field
from ..data.background import Background
from ..data.features import control_summary, pooled_features
from .evidence import _connect, _items, candidate_names, marker_rows
from .reference import read_ontology
from .scoring import TIE_ATOL, projection_matrix, rank_scores, sparse_activity


def _replay(adata, hierarchy, annotations, gene_activity):
    if adata is None or annotations is None or gene_activity is None:
        raise ValueError("请提供同次注释的 adata、annotations 和 gene_activity。")
    from .iterative import _align

    cells = pd.Index(hierarchy["cell_ids"])
    if not cells.is_unique or not adata.obs_names.is_unique or not gene_activity.obs_names.is_unique:
        raise ValueError("复核需要唯一细胞 ID。")
    if adata.n_obs != len(cells):
        raise ValueError("请传入同次注释的完整对象。")
    adata = _align(adata, cells)
    ga = _align(gene_activity, cells)
    proj = annotations["initial"]["projection"]
    if not ga.var_names.equals(pd.Index(proj["features"])):
        raise ValueError("基因活性特征轴与评分证据不一致。")
    axis, coeff, _ = projection_matrix(proj["records"], proj["candidate_columns"], len(proj["candidate_ids"]))
    return adata, ga, np.asarray(axis, dtype=int), coeff, sparse_activity(ga.X, axis)


def _background(adata, hierarchy, cells, sample_key=None, match_on=None, use_counts=False, n_neighbors=5):
    keys = [match_on] if isinstance(match_on, str) else list(match_on or [])
    if use_counts:
        layer = hierarchy["layer"]
        matrix = adata.X if layer is None else adata.layers[layer]
        keys.append(pd.Series(np.asarray(matrix.sum(axis=1)).ravel(), index=adata.obs_names,
                              name="matrix_row_sum"))
    return Background(adata, cells, sample_key, keys, n_neighbors)


def review_annotation(adata, hierarchy, annotations, gene_activity, out_dir, marker_reference=None,
                      sample_key=None, match_on=None, use_counts=False, n_neighbors=5, plot=True):
    """复用同次注释的分支、完整活性轴和 Marker 投影，不重算聚类和基因活性。"""
    adata, _, _, coeff, activity = _replay(adata, hierarchy, annotations, gene_activity)
    return compare_branches(adata, hierarchy, annotations, activity, coeff,
                            candidate_names(annotations, marker_reference), out_dir, sample_key, match_on,
                            use_counts, n_neighbors, plot)


def compare_branches(adata, hierarchy, annotations, activity, coeff, names, out_dir,
                     sample_key=None, match_on=None, use_counts=False, n_neighbors=5, plot=True):
    """样本内比较，汇总时只按可比较的目标细胞数加权。"""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    bg = _background(adata, hierarchy, adata.obs_names, sample_key, match_on, use_counts, n_neighbors)
    proj = annotations["initial"]["projection"]
    ids = proj["candidate_ids"]
    indexes = {key: i for i, key in enumerate(ids)}
    scoreable = np.asarray(proj["candidate_norms"]) > 0
    sharing = np.diff(coeff.indptr)
    refs = {(col, rec[0]): rec[3] for col, rec in zip(proj["candidate_columns"], proj["records"], strict=True)}
    axis = np.unique([r[0] for r in proj["records"]]).astype(int)
    features = np.asarray(proj["features"])[axis]
    assigned = adata.obs["annotation_branch_id"].astype(str).to_numpy()
    branches, samples, markers = [], [], []
    # 没做近邻匹配时，直接由样本均值和目标均值推导差值，避免反复切出整个对照矩阵。
    means = {}
    groups = {(stage, c["cluster"]): c for stage, item in annotations.items() for c in item["clusters"]}

    def contrast(values, j):
        if values is None:
            return dict.fromkeys(("contrast_ids", "contrast_second", "second_delta", "contrast_top",
                                  "contrast_score", "candidate_rank", "candidate_delta"))
        values[~scoreable] = np.nan
        ranks, order = rank_scores(values, ids)
        # 并列首选按 ID 排列，容差内的分数次序不影响去样本比较。
        leaders = sorted(ids[k] for k in order if ranks[k] == 1 and values[k] > TIE_ATOL)
        second = order[1] if len(order) > 1 and leaders else None
        return dict(contrast_ids=" | ".join(leaders),
                    contrast_second=names.get(ids[second], ids[second]) if second is not None else None,
                    second_delta=values[second] if second is not None else None,
                    contrast_top=" | ".join(names.get(x, x) for x in leaders),
                    contrast_score=values[order[0]] if order else None,
                    candidate_rank=int(ranks[j]) if j is not None else None,
                    candidate_delta=values[j] if j is not None else None)

    for branch in hierarchy["branches"]:
        bid = branch["branch_id"]
        members = branch["residual_positions"]
        if not members:
            continue
        target = assigned == bid
        if target.sum() != len(members) or not target[members].all():
            raise ValueError("分支成员和注释对象不一致，请选择同次注释的文件。")
        group = groups.get((branch["annotation_round"], branch["cluster"]))
        identity = branch["identity"] or {}
        candidate = identity.get("id")
        if group is None and branch["cluster"] != "-1":
            raise ValueError("缺少分支评分。")
        if group and (group["n"] != branch["n_cells"] or
                      (group["decision"]["final"] or {}).get("id") != candidate):
            raise ValueError("评分和分支不一致。")
        if candidate and not adata.obs["agcell_id"].iloc[members].eq(candidate).all():
            raise ValueError("原候选与分支记录不一致。")
        j = indexes.get(candidate)
        info = dict(branch_id=bid, n_cells=len(members), candidate=identity.get("cell_name"),
                    candidate_id=candidate, original_n=branch["n_cells"], decision=branch["resolution"])
        if group:
            for key, (code, _, score) in zip(("first", "second"), group["ranking"]):
                info[key] = names.get(code, code)
                info[key + "_score"] = score
        start = len(samples)
        total = np.zeros(len(ids))
        contributions = []
        positives = first = evaluated = 0
        member_mean = None
        for i, g, r, weights, stats in bg.pairs(target):
            if not len(g):
                continue
            row = dict(branch_id=bid, sample=bg.levels.iloc[i, 0] if sample_key is not None else None, **stats)
            if len(r):
                mean = activity.mean(g)
                if len(g) == len(members):
                    member_mean = mean
                if bg.ranks is None:
                    if i not in means:
                        means[i] = activity.mean(bg.rows[i])
                    diff = (mean - means[i]) * (len(bg.rows[i]) / len(r))
                else:
                    diff = mean - (weights @ activity.increments[r] + activity.offset)
                scores = diff @ coeff
                row.update(contrast(scores, j))
                weighted = len(g) * scores
                contributions.append((row, weighted))
                total += weighted
                evaluated += len(g)
                if j is not None and row["candidate_delta"] > TIE_ATOL:
                    positives += 1
                    first += int(row["candidate_rank"] == 1)
            samples.append(row)
        controls, main = control_summary(samples[start:])
        info.update(controls)
        usable = len(contributions)
        info.update(n_compared=evaluated, comparable_strata=usable,
                    positive_strata=positives if j is not None and usable else None,
                    first_strata=first if j is not None and usable else None,
                    largest_sample_fraction=main["n_group"] / len(members) if sample_key is not None else None)
        info.update(contrast(total / evaluated if evaluated else None, j))
        if sample_key is not None:
            info.update(largest_sample=main["sample"], largest_sample_top=main.get("contrast_top"),
                        largest_sample_rank=main.get("candidate_rank"), leave_one_out_changes=None)
        if usable > 1:
            # 样本内匹配彼此独立。固定原投影及分支，仅重算剩余样本的加权排名。
            changes = 0
            for row, weighted in contributions:
                remaining = evaluated - row["n_group"]
                other = contrast((total - weighted) / remaining, j)
                row.update(remaining_cells=remaining, without_sample_top=other["contrast_top"],
                           without_sample_rank=other["candidate_rank"])
                changes += int(other["contrast_ids"] != info["contrast_ids"])
            info["leave_one_out_changes"] = changes
        if j is not None:
            col = coeff.getcol(j).tocoo()
            if member_mean is None:
                member_mean = activity.mean(members)
            parts = member_mean[col.row] * col.data
            top = col.row[np.argsort(-parts)[:np.count_nonzero(parts > 0)]]
            info["support"] = ", ".join(
                f"{features[k]} (shared={sharing[k]}, refs={refs[j, axis[k]]})" for k in top[:3]
            )
            info["positive_markers"] = len(top)
            if len(top):
                info["top_positive_share"] = parts.max() / parts[parts > 0].sum()
                markers.append(top[0])
        branches.append(info)
    sample_table = pd.DataFrame(samples)
    sample_table.to_csv(root / "annotation_samples.csv", index=False)
    if plot and markers:
        _plot(root, activity, assigned, branches, features, list(dict.fromkeys(markers)))
    return pd.DataFrame(branches)


def _plot(root, activity, assigned, branches, features, markers):
    """每个有正贡献的分支选一项，复用标准化矩阵和 Scanpy 原生点图。"""
    import scanpy as sc
    import matplotlib.pyplot as plt
    from anndata import AnnData

    labels = {b["branch_id"]: f'{b["branch_id"]}  {b["candidate"] or "?"}' for b in branches}
    group = pd.Categorical([labels[x] for x in assigned], categories=list(labels.values()))
    obs = pd.DataFrame({"branch": group}, index=np.arange(len(group)).astype(str))
    data = AnnData(activity.increments[:, markers], obs=obs, var=pd.DataFrame(index=features[markers]))
    # 零值偏移对同一基因各群相同，按列缩放时抵消。常量基因无正贡献，不会入图。
    dots = sc.pl.dotplot(data, data.var_names.tolist(), "branch", standard_scale="var",
                         colorbar_title="Relative mean\nactivity", size_title="Detected (%)",
                         show=False, return_fig=True)
    dots.savefig(root / "marker_support.png", bbox_inches="tight", dpi=130)
    plt.close(dots.fig)


def _evidence(value, evidence_sources):
    items = value if isinstance(value, list) else [value]
    sources, titles = [], []
    for item in items:
        if isinstance(item, str) and evidence_sources is not None:
            if item not in evidence_sources:
                raise ValueError(f"证据名称 {item} 未在 evidence_sources 中声明")
            item = dict(title=item, id=evidence_sources[item])
        if isinstance(item, dict):
            title, oid = item.get("title"), item.get("id")
            if not all(isinstance(x, str) and x.strip() for x in (title, oid)):
                raise ValueError("结构化证据需要 id 和 title")
            sources.append((oid.strip(), title.strip()))
        else:
            title = item
        if not isinstance(title, str) or not title.strip():
            raise ValueError("请记录证据出处")
        titles.append(title.strip())
    if not titles:
        raise ValueError("请记录证据出处")
    return "；".join(titles), sources


def _report_identity(row, decision, sources, ontology, revised):
    """只解析所选身份及其本体关系。科学依据由复核者给出。"""
    status = decision.get("status")
    if status == "unresolved":
        return "Unresolved", "", ""
    if status not in ("supported", "broad", "revised"):
        raise ValueError("状态应为 supported、broad、revised 或 unresolved")
    if status != "revised" and row.annotation_status != "assigned":
        raise ValueError("没有可采用的原候选")
    concept = row.cell_ontology_id if pd.notna(row.cell_ontology_id) else ""
    mapping = row.cell_ontology_mapping if pd.notna(row.cell_ontology_mapping) else ""
    if status == "supported":
        cl = concept if mapping == "equivalent" else ""
        return row.cell_type_final, cl, cl or row.agcell_id
    if ontology is None:
        raise ValueError("需要 Marker Reference")

    def broader(cl):
        return cl in ontology.ancestors.get(concept, ()) or (mapping == "broader" and cl == concept)

    cl, target = decision.get("cl_id"), decision.get("agcell_id")
    if status == "broad":
        if not cl or cl not in ontology.terms or not broader(cl):
            raise ValueError("宽类需为原候选的上位 Cell Ontology 概念，请查 ancestors 和映射粒度")
        return ontology.terms[cl], cl, cl
    if not sources:
        raise ValueError("改判需引用支持新身份的比较证据对象")
    if target and not cl and target in revised:
        label, cl = revised[target]
    elif cl and not target and cl in ontology.terms:
        label = ontology.terms[cl]
    else:
        raise ValueError("改判需指定一个有效的标准 agcell_id 或 cl_id")
    if ((target and pd.notna(row.agcell_id) and target == row.agcell_id)
            or (cl and cl == concept and mapping == "equivalent")):
        raise ValueError("与原候选等价，请用 supported")
    if cl and broader(cl):
        raise ValueError("采用原候选的上位概念请用 broad")
    return label, cl, cl or target


def _report(adata, decisions, marker_reference=None, *, evidence_sources=None, copy=False):
    """分支编号仅在当前注释对象内解释。按观测索引写回，保留未涉及分支的复核。"""
    obs = adata.obs
    if not obs.index.is_unique or obs.annotation_branch_id.isna().any():
        raise ValueError("复核需要唯一的细胞 ID 和完整的分支编号。")
    branch = obs.annotation_branch_id.astype(str)
    first = obs.loc[~branch.duplicated()].set_index(branch[~branch.duplicated()])
    table = pd.DataFrame(index=first.index.rename("branch_id"))
    table["candidate"] = first.cell_type_final.astype(str)
    table["status"] = np.where(first.annotation_status == "assigned", "candidate", "unresolved")
    table["label"] = np.where(table.status == "candidate", "Candidate: " + table.candidate, "Unresolved")
    for field in ("reason", "evidence", "alternative", "conflict", "cl_id", "report_id"):
        table[field] = ""
    previous = adata.uns.get("annotation_review")
    if previous is not None:
        table.update(previous.astype(object))
        if "report_id" not in previous:
            table["report_id"] = table.cl_id
            use_original = table.status.eq("supported") & table.cl_id.eq("")
            table.loc[use_original, "report_id"] = first.loc[use_original, "agcell_id"].astype(object)
    links = []
    prior = adata.uns.get("annotation_evidence")
    if prior is not None:
        updated = set(map(str, decisions))
        links.extend((str(row.branch_id), row.object_id, row.title) for row in prior.itertuples()
                     if str(row.branch_id) in table.index and str(row.branch_id) not in updated)
    errors = []
    ontology = None
    revised = {}
    updates = [d for d in decisions.values() if d.get("status") in ("broad", "revised")]
    if updates and marker_reference:
        with _connect(marker_reference) as db:
            ontology = read_ontology(db)
            requested = [d["agcell_id"] for d in updates if d.get("agcell_id")]
            if requested:
                revised = {k: (name, cl if relation == "equivalent" else "")
                           for k, name, cl, relation in db.execute("""
                           SELECT cell_type_id,cell_type_name,cl_id,cl_relation FROM cell_types
                           WHERE release_status='included' AND cell_type_id IN (SELECT value FROM json_each(?))
                           """, (json.dumps(requested),))}

    for key, decision in decisions.items():
        bid = str(key)
        if bid not in table.index:
            errors.append(f"分支 {bid} 没有最终成员")
            continue
        status = decision.get("status")
        row = first.loc[bid]
        try:
            evidence, sources = _evidence(decision.get("evidence"), evidence_sources)
            if not str(decision.get("reason") or "").strip():
                raise ValueError("请记录复核理由")
            label, cl_id, report_id = _report_identity(row, decision, sources, ontology, revised)
        except ValueError as error:
            target = decision.get("agcell_id") or decision.get("cl_id") or ""
            errors.append(f"分支 {bid}（{row.cell_type_final}，{row.cell_ontology_id}）"
                          f"请求 {status} {target}：{error}")
            continue
        table.loc[bid, ["status", "label", "cl_id", "report_id"]] = status, label, cl_id, report_id
        for k in ("reason", "alternative", "conflict"):
            table.at[bid, k] = str(decision.get(k) or "")
        links.extend((bid, oid, title) for oid, title in sources)
        table.at[bid, "evidence"] = evidence
    if errors:
        raise ValueError("\n".join(errors))
    if copy:
        adata = adata.to_memory(copy=True) if adata.isbacked else adata.copy()
    if links:
        sources = pd.DataFrame(links, columns=["branch_id", "object_id", "title"])
        sources.index = sources.index.astype(str)
        set_anndata_field(adata, "uns", sources, key="annotation_evidence")
    else:
        adata.uns.pop("annotation_evidence", None)

    # 仅等价映射可以共享概念。宽映射的原亚型仍以 AGCELL 身份区分。
    exact = first.cell_ontology_mapping.eq("equivalent") & first.cell_ontology_id.notna()
    pending = table.status.eq("candidate")
    table.loc[pending, "report_id"] = "candidate:" + first.loc[pending, "agcell_id"].astype(str)
    # 相同概念选取一致的展示名，独立于细胞顺序。来源与采用层级仍按分支保存。
    aliases = table.loc[exact, "candidate"].groupby(first.loc[exact, "cell_ontology_id"], observed=True).min()
    concepts = table.cl_id.ne("")
    names = table.loc[concepts].groupby("cl_id").label.min()
    names.update(aliases)
    table.loc[concepts, "label"] = table.loc[concepts, "cl_id"].map(names)
    ambiguous = table.groupby("label").report_id.transform("nunique").gt(1) & table.report_id.ne("")
    table.loc[ambiguous, "label"] += " (" + table.loc[ambiguous, "report_id"] + ")"
    for name, field in (("cell_type_report", "label"), ("cell_type_report_id", "report_id"),
                        ("annotation_review_status", "status")):
        set_anndata_field(adata, "obs", branch.map(table[field]).astype("category"), key=name)
    set_anndata_field(adata, "uns", table, key="annotation_review")
    return adata


def report_annotation(adata, decisions, marker_reference=None, evidence_sources=None):
    """输出派生对象。未复核的候选不计为已支持，替代解释不直接写成身份。"""
    return _report(adata, decisions, marker_reference, evidence_sources=evidence_sources, copy=True)


def _drop_feature(means, coeff, feature, ids, values, norm2):
    """对所有候选去掉同一特征，重新做 L2 归一化；没有剩余特征的签名不可评分。"""
    removed = coeff.getrow(feature).toarray().ravel()
    remaining = norm2 - removed**2
    scores = values - means[feature] * removed
    valid = remaining > TIE_ATOL
    scores[valid] /= np.sqrt(remaining[valid])
    scores[~valid] = np.nan
    ranks, order = rank_scores(scores, ids)
    leaders = [ids[k] for k in order if ranks[k] == 1 and scores[k] > TIE_ATOL]
    return ranks, leaders


def marker_support(adata, hierarchy, annotations, gene_activity, branches, candidate, reference, review):
    """只在请求时检查最终成员、指定竞争身份和可比背景。不改变原注释。"""
    adata, ga, axis, coeff, activity = _replay(adata, hierarchy, annotations, gene_activity)
    proj = annotations["initial"]["projection"]
    labels = adata.obs.annotation_branch_id.astype(str)
    options = dict(hierarchy.get("review") or {}) if review is None else dict(review)
    options.pop("plot", None)
    requested = _items(candidate) if candidate is not None else None
    defaults = [(b["identity"] or {}).get("id") for b in branches]
    if requested is None and None in defaults:
        raise ValueError("存在无原候选分支，请指定待查候选 ID。")
    markers = marker_rows(proj, requested if requested is not None else defaults)
    refs = set(_items(reference)) if reference is not None else None
    if refs is not None and (not refs or not refs.issubset(set(labels)) or
                             any(b["branch_id"] in refs for b in branches)):
        raise ValueError("参照应为其他有最终成员的分支编号。")
    bg = _background(adata, hierarchy, adata.obs_names, **options) if refs is None else None
    norm2 = np.asarray(coeff.power(2).sum(axis=0)).ravel()
    frames = []
    for branch, original in zip(branches, defaults):
        bid = branch["branch_id"]
        rows = branch["residual_positions"]
        if not rows or labels.eq(bid).sum() != len(rows) or not labels.iloc[rows].eq(bid).all():
            raise ValueError(f"分支 {bid} 须为同次注释且有最终成员。")
        frame = markers if requested is not None else markers[markers.candidate == original]
        if frame.empty:
            continue
        restricted = slice(None)
        if refs is not None:
            restricted = np.flatnonzero(labels.isin(refs | {bid}))
            bg = _background(adata, hierarchy, adata.obs_names[restricted], **options)
        target = labels.iloc[restricted].eq(bid).to_numpy()
        selected = np.searchsorted(axis, frame.feature)
        cols, inverse = np.unique(selected, return_inverse=True)
        raw = ga[:, axis[cols]].X
        summary, controls = pooled_features(activity.increments[:, cols][restricted], bg.pairs(target), len(rows),
                                            detected=(raw != 0)[restricted])
        frame = frame.reset_index(drop=True)
        frame["branch_id"] = bid
        for key, value in (controls | summary).items():
            if key in ("mean_group", "mean_reference"):
                value = value + activity.offset[cols]
                key += "_z"
            frame[key] = value if np.isscalar(value) else value[inverse]
        frame.rename(columns={"delta_mean": "delta_z"}, inplace=True)
        frame["contrast_contribution"] = frame.delta_z * frame.weight
        _contributions(frame, proj, coeff, selected, activity.mean(rows), norm2)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else markers


def _contributions(frame, proj, coeff, selected, means, norm2):
    ids = proj["candidate_ids"]
    # 原分支可能已分出子群。去掉特征前后均对同一批最终成员排名。
    values = means @ coeff
    values[np.asarray(proj["candidate_norms"]) == 0] = np.nan
    ranks, _ = rank_scores(values, ids)
    frame["member_rank"] = frame.candidate.map(dict(zip(ids, ranks)))
    frame["mean_z"] = means[selected]
    frame["contribution"] = frame.mean_z * frame.weight
    frame["shared_in_query"] = frame.groupby("feature").candidate.transform("nunique")
    positive = frame.contribution.clip(lower=0)
    sums = positive.groupby(frame.candidate).transform("sum")
    frame["positive_share"] = positive / sums.where(sums > 0)
    frame["drop_rank"] = np.nan
    frame["drop_leaders"] = ""
    frame["dropped_feature"] = ""
    # 同一分支共享首要特征的候选只重排一次。
    top = positive[sums > 0].groupby(frame.candidate).idxmax()
    for feature, indexes in top.groupby(selected[top.to_numpy(dtype=int)]):
        ranks, leaders = _drop_feature(means, coeff, feature, ids, values, norm2)
        mask = frame.candidate.isin(indexes.index)
        frame.loc[mask, "dropped_feature"] = frame.at[indexes.iloc[0], "gene"]
        frame.loc[mask, "drop_rank"] = frame.loc[mask, "candidate"].map(
            {key: ranks[ids.index(key)] or np.nan for key in indexes.index})
        frame.loc[mask, "drop_leaders"] = ", ".join(leaders)
