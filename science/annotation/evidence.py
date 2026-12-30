"""只读查阅 Marker Reference 与已保存的 ICTA 结果。返回可继续筛选、绘图的表。"""
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from .reference import ALL, _scope, read_ontology


def _connect(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def _items(value):
    return [str(v) for v in (value if isinstance(value, (list, tuple, pd.Series, pd.Index, np.ndarray)) else [value])]


def _filter(conditions, args, value, *columns):
    if value is not None:
        args.append(json.dumps(_items(value), ensure_ascii=False))
        conditions.append("(" + " OR ".join(
            f"{col} COLLATE NOCASE IN (SELECT value FROM json_each(?{len(args)}))"
            for col in columns) + ")")


def query_markers(marker_reference, species, tissue=None, cell_types=None, genes=None,
                  evidence=False, original_tissue=None, direction=None, disease=None, source=None):
    """汇总沿用 ICTA 的作用域。原始行可独立查看明确组织、负向和来源证据。"""
    with _connect(marker_reference) as db:
        taxon, scope = _scope(db, species, tissue)
        evidence = evidence or any(v is not None for v in (original_tissue, direction, disease, source))
        args = [taxon]
        conditions = ["m.species_id=?1", "c.release_status='included'"]
        if evidence:
            table = "marker_evidence"
            fields = """m.evidence_id, m.tissue_id, m.original_tissue, m.original_uberon_id,
                m.original_cell_name, m.original_gene_name, m.marker_direction, m.source_database,
                m.source_table, m.source_row_1based, m.reference, m.source_attribution, m.pmid,
                m.publication_title, m.publication_year, m.technology, m.series_id, m.disease_category,
                m.disease, m.condition, m.disease_ontology_id, m.log2fc, m.p_value, m.adjusted_p_value,
                m.pct1, m.ecs_global, m.ecs_tissue_specific, m.sps_global, m.sps_tissue_specific"""
            if scope != ALL:
                conditions.append("(m.tissue_id=?2 OR m.tissue_id IS NULL)")
                args.append(scope)
            _filter(conditions, args, original_tissue, "m.original_tissue", "m.original_uberon_id")
            _filter(conditions, args, direction, "m.marker_direction")
            _filter(conditions, args, disease, "m.disease", "m.condition", "m.disease_category", "m.disease_ontology_id")
            _filter(conditions, args, source, "m.source_database", "m.reference", "m.source_table")
        else:
            table = "marker_support"
            args.append(scope)
            conditions.append("m.scope_key=?2")
            fields = "m.scope_key, m.record_count, m.reference_count"
        _filter(conditions, args, cell_types, "c.cell_type_id", "c.cell_type_name", "c.cl_id")
        _filter(conditions, args, genes, "m.gene_id", "g.gene_symbol")
        return pd.read_sql_query(f"""SELECT m.cell_type_id, c.cell_type_name, c.cl_id, c.cl_relation,
            m.gene_id, g.gene_symbol, m.species_id, {fields}
            FROM {table} m JOIN cell_types c USING(cell_type_id) LEFT JOIN genes g USING(gene_id)
            WHERE {' AND '.join(conditions)} ORDER BY m.cell_type_id, m.gene_id""", db, params=args)


def cell_type_relations(marker_reference, cell_types, relation="children", concepts_only=False):
    """查标准映射或 is_a 路径。共同上位取含自身闭包中最具体的概念。"""
    keys = list(dict.fromkeys(_items(cell_types)))
    if not keys or relation not in ("self", "children", "parents", "ancestors", "common"):
        raise ValueError("请提供标准身份，relation 可选 self、children、parents、ancestors、common。")
    with _connect(marker_reference) as db:
        # 标准身份只返回其本身。用 CL 编号查 self 时才展开同概念映射。
        identities = pd.read_sql_query("""
            WITH q AS (SELECT value AS requested FROM json_each(?))
            SELECT q.requested, c.cl_id, t.cl_name, c.cell_type_id, c.cell_type_name, c.cl_relation
            FROM q JOIN cell_types c ON (c.cell_type_id=q.requested COLLATE NOCASE
                OR c.cell_type_name=q.requested COLLATE NOCASE) AND c.release_status='included'
            LEFT JOIN cl_terms t ON t.cl_id=c.cl_id
            UNION ALL
            SELECT q.requested, t.cl_id, t.cl_name, c.cell_type_id, c.cell_type_name, c.cl_relation
            FROM q JOIN cl_terms t ON (t.cl_id=q.requested COLLATE NOCASE OR t.cl_name=q.requested COLLATE NOCASE)
            LEFT JOIN cell_types c ON c.cl_id=t.cl_id AND c.release_status='included'
            ORDER BY 1, 2, 4""", db, params=(json.dumps(keys),))
        if relation == "self":
            result = identities.drop(columns="requested")
            if concepts_only:
                result = result[["cl_id", "cl_name"]].dropna()
            result.insert(0, "query_cl_id", result.cl_id)
            return result.drop_duplicates(ignore_index=True)

        origins = identities.cl_id.dropna().unique()
        if relation == "common":
            mapped = identities.groupby("requested").cl_id.nunique()
            invalid = [k for k in keys if mapped.get(k) != 1]
            if invalid:
                raise ValueError(f"需要每项都有唯一的 CL 映射，请先查 self：{invalid}")
        graph = read_ontology(db)
        if relation == "common":
            shared = set.intersection(*(set(graph.ancestors[k]) | {k} for k in origins))
            common = graph.most_specific(shared)
        rows = []
        path = relation in ("ancestors", "common")
        for key in origins:
            if relation == "children":
                related = [k for k, parents in graph.parents.items() if key in parents]
            elif relation == "parents":
                related = graph.parents[key]
            elif relation == "ancestors":
                related = graph.ancestors[key]
            else:
                related = common
            for target in sorted(related):
                row = [key, target, graph.terms[target]]
                if path:
                    row.append(" → ".join(graph.path(key, target)))
                rows.append(row)
        result = pd.DataFrame(rows, columns=["query_cl_id", "cl_id", "cl_name"] + (["path"] if path else []))
        if concepts_only:
            return result
        names = pd.read_sql_query("""SELECT cl_id, cell_type_id, cell_type_name, cl_relation FROM cell_types
            WHERE release_status='included' AND cl_id IN (SELECT value FROM json_each(?))
            ORDER BY cell_type_id""", db, params=(json.dumps(result.cl_id.unique().tolist()),))
        return result.merge(names, how="left", on="cl_id")


def candidate_names(annotations, marker_reference):
    names = annotations["initial"]["projection"].get("candidate_names")
    if names:
        return names
    if marker_reference is not None:
        with _connect(marker_reference) as db:
            return dict(db.execute("SELECT cell_type_id,cell_type_name FROM cell_types"))
    names = {}
    for stage in annotations.values():
        for row in stage["clusters"]:
            d = row["decision"]
            for item in [d["original"], d["final"], *(p["competitor"] for p in d["pairs"])]:
                if item:
                    names[item["id"]] = item["cell_name"]
    return names


def inspect_annotation(hierarchy, view="branches", branch=None, annotations=None, subdivisions=None,
                       candidate=None, gene_activity=None, local_cluster=None, marker_reference=None,
                       adata=None, reference=None, review=None, local_refinement=None):
    """按原分支和父分支内局部编号提取证据，保留尚未采纳的群体。"""
    branches = hierarchy["branches"]
    if view == "branches":
        rows = []
        for b in branches:
            if branch is not None and b["branch_id"] != str(branch):
                continue
            identity = b["identity"] or {}
            rows.append({k: b[k] for k in ("branch_id", "parent", "level", "cluster", "n_cells",
                                            "resolution", "stopping_reason")} |
                        dict(final_cells=len(b["residual_positions"]), cell_type=identity.get("cell_name"),
                             candidate=identity.get("id"), score=identity.get("score")))
        return pd.DataFrame(rows)
    if view == "support":
        from .review import marker_support
        if local_cluster is not None:
            raise ValueError("support 以最终分支为单位，局部群请用 members 与 compare_features。")
        index = {b["branch_id"]: b for b in branches}
        bids = list(dict.fromkeys(_items(branch)))
        if not bids or set(bids) - index.keys():
            raise ValueError("请从 branches 选择有效的 branch_id")
        return marker_support(adata, hierarchy, annotations, gene_activity,
                              [index[k] for k in bids], candidate, reference, review)
    b = next((b for b in branches if b["branch_id"] == str(branch)), None)
    if not b:
        raise ValueError("请从 branches 选择有效的 branch_id")
    bid = b["branch_id"]
    if view == "comparisons":
        if subdivisions is None:
            raise ValueError("comparisons 需要 subdivisions")
        keys = ("support", "support_n", "opposite_n", "ties")
        columns = ["branch_id", "q3", "threshold", "qualifies"]
        for side in ("x", "y"):
            columns.append(side)
            columns.extend(f"{side}_{k}" for k in ("candidate", "cell_type", "score", *keys))
        rows = []
        for pair in subdivisions.get(bid, {}).get("comparisons", []):
            if local_cluster is not None and str(local_cluster) not in (pair["x"], pair["y"]):
                continue
            row = [bid, pair["q3"], hierarchy["q3_threshold"], pair["qualifies"]]
            for side in ("x", "y"):
                original = pair[f"{side}_original"] or {}
                direction = pair[f"{side}_direction"] or {}
                row.extend([pair[side], original.get("id"), original.get("cell_name"), original.get("score")])
                row.extend(direction.get(k) for k in keys)
            rows.append(row)
        return pd.DataFrame(rows, columns=columns)
    positions = np.asarray(b["positions"], dtype=int)
    if view == "embedding":
        import anndata as ad
        import h5py

        if local_refinement is None:
            raise ValueError("embedding 需要同次注释的 local_refinement.h5")
        ids = hierarchy["cell_ids"]
        if (positions < 0).any() or (positions >= len(ids)).any():
            raise ValueError("分支位置超出细胞范围")
        cells = pd.Index([ids[i] for i in positions], name="cell_id")
        with h5py.File(local_refinement, "r") as handle:
            key = f"{bid}/X_spectral"
            if key not in handle:
                raise ValueError("该分支没有保存局部谱表示，请核对分支和注释来源")
            node = handle[bid]
            if not cells.is_unique or node["X_spectral"].shape[0] != len(cells):
                raise ValueError("分支成员与局部谱表示不匹配")
            # 旧文件只有父分支位置，新文件可直接核对行身份。
            if "cell_ids" in node and not cells.equals(pd.Index(ad.io.read_elem(node["cell_ids"]))):
                raise ValueError("局部谱表示与分支细胞 ID 或顺序不一致")
            x = ad.io.read_elem(node["X_spectral"])
            if local_cluster is not None:
                keep = ad.io.read_elem(node["labels"]).astype(str) == str(local_cluster)
                if not keep.any():
                    raise ValueError("该分支没有指定的局部群")
                x, cells = x[keep], cells[keep]
        return pd.DataFrame(x, index=cells, columns=[f"spectral_{i+1}" for i in range(x.shape[1])])
    children = (subdivisions or {}).get(bid, {}).get("children", [])
    if local_cluster is not None:
        child = next((v for v in children if v["cluster"] == str(local_cluster)), None)
        if not child:
            raise ValueError("请提供 subdivisions 和该分支的局部群编号")
        positions = positions[child["local_positions"]]
    if view == "members":
        group = {i: c["cluster"] for c in children for i in c["local_positions"]}
        local = {value: i for i, value in enumerate(b["positions"])}
        residual = set(b["residual_positions"])
        return pd.DataFrame({"cell_id": [hierarchy["cell_ids"][i] for i in positions],
                             "branch_id": bid, "local_cluster": [group.get(local[i]) for i in positions],
                             "final_here": [i in residual for i in positions]})
    if view == "children":
        if subdivisions is None:
            raise ValueError("children 需要 subdivisions")
        paired = subdivisions.get(bid, {}).get("comparisons", [])
        scores = {r["cluster"]: r for r in (annotations or {}).get(bid, {}).get("clusters", [])}
        rows = []
        for child in children:
            key = child["cluster"]
            identity = scores.get(key, {}).get("decision", {}).get("original") or {}
            q = [p["q3"] for p in paired if key in (p["x"], p["y"]) and p["q3"] is not None]
            rows.append(dict(local_cluster=key, n_cells=len(child["local_positions"]), retained=child["retained"],
                             first_candidate=identity.get("cell_name"), best_pair_q3=max(q, default=None)))
        return pd.DataFrame(rows, columns=["local_cluster","n_cells","retained","first_candidate","best_pair_q3"])
    if annotations is None:
        raise ValueError("请提供同次注释的 annotations")
    stage, label = (b["annotation_round"], b["cluster"]) if local_cluster is None else (bid, str(local_cluster))
    group = next((r for r in annotations[stage]["clusters"] if r["cluster"] == label), None)
    if not group or group["n"] != len(positions):
        raise ValueError("未找到匹配的评分记录，请检查分支与证据来源")
    decision = group["decision"]
    if view == "ranking":
        names = candidate_names(annotations, marker_reference)
        df = pd.DataFrame(group["ranking"], columns=["candidate", "rank", "score"])
        df.insert(1, "cell_type", df.candidate.map(names))
        df["reported"] = df.candidate == (decision["final"] or {}).get("id")
        df["initial_leader"] = df.candidate.isin(decision["leaders"])
        df["decision_reason"] = decision["reason"]
        if candidate is not None:
            df = df[df.candidate.isin(_items(candidate))]
        return df
    if view != "markers":
        raise ValueError("view: branches, children, members, embedding, comparisons, ranking, markers, support")
    proj = annotations["initial"]["projection"]
    requested = _items(candidate) if candidate is not None else decision["leaders"]
    df = marker_rows(proj, requested)
    if gene_activity is not None and not df.empty:
        from .scoring import sparse_activity
        from .iterative import _align
        if not gene_activity.var_names.equals(pd.Index(proj["features"])):
            raise ValueError("基因活性特征轴与评分证据不一致")
        aligned = _align(gene_activity, pd.Index(hierarchy["cell_ids"]))
        features = np.unique(df.feature)
        activity = sparse_activity(aligned.X, features)
        df["mean_z"] = activity.mean(positions)[np.searchsorted(features, df.feature)]
        df["contribution"] = df.mean_z * df.weight
    return df


def marker_rows(proj, requested):
    ids = proj["candidate_ids"]
    columns = {ids.index(k) for k in requested}
    freq = Counter(r[0] for r in proj["records"])
    rows = []
    for rec, j in zip(proj["records"], proj["candidate_columns"], strict=True):
        if j not in columns:
            continue
        i, gene, records, refs, _ = rec
        rows.append(dict(candidate=ids[j], feature=i, gene=proj["features"][i], gene_id=gene,
                         record_count=records, reference_count=refs, shared_candidates=freq[i],
                         weight=(1 + np.log(max(1, refs))) / proj["candidate_norms"][j]))
    return pd.DataFrame(rows, columns=["candidate","feature","gene","gene_id","record_count",
                                    "reference_count","shared_candidates","weight"])
