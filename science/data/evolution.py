"""联合词表中的 cCRE 身份、分群证据和定向配对。"""

from itertools import product
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from science.atac.regions import open_text
from science.models.weights import model_state, read_json


def _table(data):
    return pd.read_csv(data, sep="\t", comment="#") if isinstance(data, (str, Path)) else data


def extract_ccre_embeddings(weights, members, *, model_config=None, offset=4):
    """每个联合 token 一行，成员位置另表保留，绝不按成员数复制表示。"""
    cfg = read_json(model_config) or {}
    offset = cfg.get("architecture", cfg).get("ccre_offset", offset)
    weight = model_state(weights)["ccre_emb.weight"][offset:]
    tokens = np.arange(offset, len(weight) + offset)
    table = _table(members)
    categories = table.drop_duplicates("joint_token").set_index("joint_token").loc[tokens, "category"]
    obs = pd.DataFrame(
        dict(joint_token=tokens, category=pd.Categorical(categories.to_numpy())), index=tokens.astype(str)
    )
    return ad.AnnData(
        obs=obs,
        obsm={"X_ccre_identity": weight.detach().numpy()},
        uns={"entity_type": "ccre_token", "ccre_offset": offset},
    )


def ccre_members(adata, members, *, groupby="louvain", role=None):
    """将所选分群沿 token 轴映射回原始物种坐标，保留一对多成员。"""
    table = _table(members)
    if role is not None:
        table = table.loc[table.role == role]
    clusters = adata.obs.set_index("joint_token")[groupby].rename("cluster")
    return table.drop(columns="cluster", errors="ignore").join(clusters, on="joint_token", how="inner")


def _centers(values, indicator, counts):
    sums = np.zeros((len(counts), values.shape[1]))
    squares = np.zeros(len(counts))
    for start in range(0, len(values), 16384):
        block = slice(start, start + 16384)
        x = values[block].astype(np.float64, copy=False)
        sums += indicator[block].T @ x
        squares += indicator[block].T @ np.einsum("ij,ij->i", x, x)
    centers = sums / counts[:, None]
    radius = np.sqrt(np.maximum(0, squares / counts - np.einsum("ij,ij->i", centers, centers)))
    return centers, radius


def review_ccre_groups(
    adata,
    *,
    groupby="louvain",
    use_rep="X_ccre_identity",
    graph="connectivities",
    coordinates="X_umap",
    promoter_hits=None,
):
    """提供合并分群的证据，是否合并由研究者决定。"""
    from scipy.spatial.distance import pdist

    labels = adata.obs[groupby]
    codes, groups = pd.factorize(labels, sort=True)
    valid = np.flatnonzero(codes >= 0)
    indicator = sparse.csr_matrix(
        (np.ones(len(valid)), (valid, codes[valid])), shape=(adata.n_obs, len(groups))
    )
    sizes = np.bincount(codes[valid])
    counts = pd.crosstab(labels, adata.obs.category).reindex(
        index=groups, columns=["shared", "anchor_specific", "partner_specific"], fill_value=0
    )
    counts = counts.join(counts.div(sizes, axis=0).add_suffix("_fraction"))
    counts["tokens"] = sizes
    if promoter_hits is not None:
        hits = promoter_hits if isinstance(promoter_hits, list) else [promoter_hits]
        tokens = set().union(*(set(_table(h)["joint_token"]) for h in hits))
        covered = adata.obs.joint_token.isin(tokens) & adata.obs.category.eq("shared")
        n = np.bincount(codes[covered & (codes >= 0)], minlength=len(groups))
        counts["promoter_shared_tokens"] = n
        counts["fraction_of_shared"] = n / counts.shared.replace(0, np.nan)
        counts["fraction_of_all"] = n / sizes
    center, counts["embedding_rms_radius"] = _centers(adata.obsm[use_rep], indicator, sizes)
    counts["centroid_norm"] = np.linalg.norm(center, axis=1)
    i, j = np.triu_indices(len(groups), 1)
    pairs = pd.DataFrame(
        dict(
            first=groups[i],
            second=groups[j],
            centroid_distance=pdist(center),
            centroid_cosine=1 - pdist(center, "cosine"),
        )
    )
    if graph in adata.obsp:
        edges = (indicator.T @ adata.obsp[graph] @ indicator).toarray()
        degree = edges.sum(axis=1)
        scale = np.sqrt(degree[i] * degree[j])
        pairs["graph_weight"] = edges[i, j]
        pairs["normalized_graph_weight"] = np.divide(
            edges[i, j], scale, out=np.zeros_like(scale), where=scale > 0
        )
    if coordinates in adata.obsm:
        xy, counts["umap_rms_radius"] = _centers(adata.obsm[coordinates], indicator, sizes)
        for dim, column in enumerate(xy.T, 1):
            counts[f"umap_{dim}"] = column
        pairs["umap_centroid_distance"] = pdist(xy)
    return dict(composition=counts, centroids=pd.DataFrame(center, index=groups), comparisons=pairs)


def _unit(values):
    import faiss

    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Cosine pairing requires finite cCRE embeddings.")
    faiss.normalize_L2(values)
    return values


def pair_batches(embeddings, query_rows, candidate_rows, k, random):
    """Index candidates once, batch queries and preserve native FAISS tie ordering."""
    import faiss

    if type(k) is not int or k < 1:
        raise ValueError("Choose a positive integer top K.")
    effective = min(k, len(candidate_rows))
    if not effective or not len(query_rows):
        return
    index = faiss.IndexFlatIP(embeddings.shape[1])
    batch_size = 4096
    for start in range(0, len(candidate_rows), batch_size):
        index.add(_unit(embeddings[candidate_rows[start : start + batch_size]]))
    for start in range(0, len(query_rows), batch_size):
        query = _unit(embeddings[query_rows[start : start + batch_size]])
        scores, best = index.search(query, effective)
        background = np.stack([random.choice(index.ntotal, effective, replace=False) for _ in query])
        background_scores = np.empty(background.shape, dtype=np.float32)
        # Score random pairs for comparison without allocating a batch × K × dimension array.
        for rank in range(effective):
            neighbors = index.reconstruct_batch(background[:, rank])
            background_scores[:, rank] = np.einsum("ij,ij->i", query, neighbors)
        yield start, (best, scores), (background, background_scores)


def identify_macro_ccres(
    adata,
    members,
    *,
    groupby="louvain",
    clusters=None,
    direction="anchor_to_partner",
    k=5,
    seed=0,
    use_rep="X_ccre_identity",
):
    frame = ccre_members(adata, members, groupby=groupby).reset_index(drop=True)
    axis = pd.Index(adata.obs.joint_token)
    random = np.random.default_rng(seed)
    directions = {
        "anchor_to_partner": ["anchor"],
        "partner_to_anchor": ["partner"],
        "bidirectional": ["anchor", "partner"],
    }[direction]
    keys = ["joint_token", "original_index", "region", "species", "assembly"]
    columns = [key for key in keys if key in frame]
    for key in ("region", "assembly", "species"):
        if key in frame:
            frame[key] = frame[key].astype("category")
    chunks, counts = [], []
    labels = frame.cluster.astype("string")
    if clusters is None or isinstance(clusters, str) and clusters == "all":
        clusters = adata.obs[groupby].dropna().sort_values().unique()
    for cluster in np.atleast_1d(clusters):
        subset = frame.loc[labels == str(cluster)]
        for role in directions:
            other = "partner" if role == "anchor" else "anchor"
            left, right = [subset.loc[subset.category == r + "_specific", columns] for r in (role, other)]
            name = role + "_to_" + other
            counts.append(
                dict(
                    cluster=cluster,
                    direction=name,
                    queries=len(left),
                    candidates=len(right),
                    effective_k=min(k, len(right)),
                )
            )
            for start, best, control in pair_batches(
                adata.obsm[use_rep],
                axis.get_indexer(left.joint_token),
                axis.get_indexer(right.joint_token),
                k,
                random,
            ):
                for kind, (positions, scores) in (("embedding", best), ("random", control)):
                    n, width = scores.shape
                    chunks.append(
                        pd.DataFrame(
                            dict(
                                query_row=np.repeat(left.index[start : start + n], width),
                                candidate_row=right.index.to_numpy()[positions.ravel()],
                                cluster=cluster,
                                direction=name,
                                method=kind,
                                cosine_similarity=scores.ravel(),
                                rank=np.tile(np.arange(1, width + 1), n),
                            )
                        )
                    )
    pairs = (
        pd.concat(chunks, ignore_index=True)
        if chunks
        else pd.DataFrame(
            columns=[
                "cluster",
                "direction",
                "method",
                "query_row",
                "candidate_row",
                "rank",
                "cosine_similarity",
            ]
        )
    )
    for side in ("query", "candidate"):
        indices = pairs.pop(side + "_row").to_numpy(dtype=int)
        for key in columns:
            pairs[side + "_" + key] = frame[key].array.take(indices)
    return dict(pairs=pairs, counts=pd.DataFrame(counts))


def _genes(hits, namespace, mapping):
    column = {"annotation_gene": "gene_id", "ensembl_gene": "ensembl_gene_id", "ncbi_gene": "ncbi_gene_id"}[
        namespace
    ]
    result = {}
    for row in _table(hits).itertuples():
        genes, complete = result.setdefault(row.joint_token, ({}, True))
        value = getattr(row, column)
        gene = str(value) if pd.notna(value) and value != "." else ""
        ids = mapping.get(str(row.gene_id), {gene} if gene else set())
        for identifier in ids:
            genes.setdefault(identifier, set()).add(str(row.gene_id))
        result[row.joint_token] = genes, complete and bool(ids)
    return result


def macro_gene_evidence(
    pairs, anchor_hits, partner_hits, relationships, *, anchor_side=None, namespace_a=None, namespace_b=None
):
    """所有并列最近基因中任意一对有证据即计支持。未解析配对单列，排除在 Fisher 分母外。"""
    from scipy.stats import fisher_exact

    metadata = {}
    if isinstance(relationships, (str, Path)):
        with open_text(relationships) as stream:
            for line in stream:
                if not line.startswith("#"):
                    break
                key, _, val = line[1:].partition("=")
                metadata[key.strip()] = val.strip()
        relationships = pd.read_csv(relationships, sep="\t", comment="#", dtype=str, keep_default_na=False)
    maps = {"a": {}, "b": {}}
    known = set()
    for row in relationships.itertuples():
        kind = getattr(row, "record_type", "relationship")
        if kind in ("map_a", "map_b"):
            maps[kind[-1]].setdefault(str(row.gene_a), set()).add(str(row.gene_b))
        else:
            known.add((str(row.gene_a), str(row.gene_b)))
    by_side = {
        "a": namespace_a or metadata.get("namespace_a", "ensembl_gene"),
        "b": namespace_b or metadata.get("namespace_b", "ensembl_gene"),
    }
    if anchor_side is None:
        anchor_side = "a"
        if (
            metadata.get("species_a")
            and metadata.get("species_b")
            and not pairs.empty
            and "query_species" in pairs
        ):
            from science.annotation.reference import _vocabulary

            aliases = _vocabulary()["species_aliases"]

            def species(value):
                value = str(value).replace("_", " ").casefold().strip().removeprefix("ncbitaxon:")
                ids = aliases.get(value, [])
                return ids[0].split(":")[-1] if len(ids) == 1 else value

            row = pairs.iloc[0]
            query, candidate = species(row.query_species), species(row.candidate_species)
            observed = (query, candidate) if row.direction == "anchor_to_partner" else (candidate, query)
            declared = species(metadata["species_a"]), species(metadata["species_b"])
            if observed == declared[::-1]:
                anchor_side = "b"
            elif observed != declared:
                raise ValueError("Check species names and specify the relationship table's anchor_side.")
    second = "b" if anchor_side == "a" else "a"
    anchor = _genes(anchor_hits, by_side[anchor_side], maps[anchor_side])
    partner = _genes(partner_hits, by_side[second], maps[second])
    records, supported = [], set()
    empty = (set(), False)
    for row in pairs.itertuples():
        forward = row.direction == "anchor_to_partner"
        x, y = row.query_joint_token, row.candidate_joint_token
        a, ar = anchor.get(x if forward else y, empty)
        b, br = partner.get(y if forward else x, empty)
        matches = sorted(
            (i, j) for i, j in product(a, b) if ((i, j) if anchor_side == "a" else (j, i)) in known
        )
        status = "supported" if matches else ("no_recorded_relationship" if ar and br else "unresolved")
        if row.method == "embedding":
            for i, j in matches:
                supported.update(
                    (row.cluster, row.direction, i, j, x_gene, y_gene) for x_gene, y_gene in product(a[i], b[j])
                )
        records.append(
            (status, "|".join(sorted(a)), "|".join(sorted(b)), "|".join(i + ":" + j for i, j in matches))
        )
    result = pairs.copy()
    columns = ["gene_evidence", "anchor_gene_ids", "partner_gene_ids", "supporting_gene_relationships"]
    result[columns] = pd.DataFrame(records, columns=columns, index=result.index)
    stats = []
    for (cluster, direction), group in result.groupby(["cluster", "direction"], observed=True):
        tab = pd.crosstab(group.method, group.gene_evidence).reindex(
            index=["embedding", "random"],
            columns=["supported", "no_recorded_relationship", "unresolved"],
            fill_value=0,
        )
        odds, p = fisher_exact(tab.iloc[:, :2].to_numpy(), alternative="greater")
        stats.append(
            dict(
                cluster=cluster,
                direction=direction,
                odds_ratio=odds,
                p_value=p,
                **{f"{m}_{k}": tab.loc[m, k] for m in tab.index for k in tab.columns},
            )
        )
    return dict(
        evidence=result,
        enrichment=pd.DataFrame(stats),
        supported_genes=pd.DataFrame(
            sorted(supported, key=str),
            columns=[
                "cluster",
                "direction",
                "anchor_gene",
                "partner_gene",
                "anchor_annotation_gene",
                "partner_annotation_gene",
            ],
        ),
    )
