"""在同一条有效序列上比较 cCRE 删除前后表示。"""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from . import epiagent
from .inputs import matrix
from .training import seed_all
from .weights import model_state, read_json
from science.evaluation.knockout import describe
from science.progress import batches


def frequencies(counts, global_weights=None):
    if isinstance(global_weights, (str, Path)):
        global_weights = np.load(global_weights, allow_pickle=False)
    weights = (
        np.asarray(counts.sum(axis=0, dtype=np.float64)).ravel()
        if global_weights is None
        else np.asarray(global_weights, dtype=np.float64).reshape(-1)
    )
    if weights.shape != (counts.shape[1],) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid frequency weights for the canonical vocabulary")
    return np.where(weights == 0, 1.0, weights)


def sentences(counts, weights, max_length):
    from epiagent.dataset import CellDataset

    # Row normalization, positive global scaling and log1p preserve within-cell order.
    # CSR indices are canonical and sorted, including the tie break for equal ranks.
    result = []
    for start, end in zip(counts.indptr[:-1], counts.indptr[1:]):
        columns = counts.indices[start:end]
        scores = counts.data[start:end] / weights[columns]
        row = (columns[np.argsort(-scores, kind="stable")] + 4).tolist()
        if len(row) > max_length - 2:
            # Edits and coverage operate on the effective cCREs without CLS and SEP.
            row = CellDataset([row], max_length=max_length, is_random=True)[0][1:-1].tolist()
        result.append(row)
    return result


def scenarios(targets, mode, combinations):
    groups = {}
    if mode in ("independent", "both"):
        groups.update({v: [v] for v in targets})
    if mode == "joint" or (mode == "both" and len(targets) > 1):
        groups["joint"] = targets
    groups.update(combinations or {})
    return groups


def edit(sentences, tokens, rng=None):
    modified, deletions, indices = [], [], []
    for i, row in enumerate(sentences):
        removed = [value for value in row if value in tokens]
        if removed and rng is not None:
            removed = rng.choice(row, size=len(removed), replace=False).tolist()
        deletions.append(removed)
        if removed:
            drop = set(removed)
            indices.append(i)
            modified.append([value for value in row if value not in drop])
    return modified, deletions, indices


def paired_effect(before, after):
    a = np.asarray(before, dtype=np.float64)
    b = np.asarray(after, dtype=np.float64)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    dot = np.einsum("ij,ij->i", a, b)
    cosine = 1 - np.clip(np.divide(dot, norm, out=np.full(len(a), np.nan), where=norm > 0), -1, 1)
    displacement = np.linalg.norm(b - a, axis=1)
    cosine[(displacement == 0) & (norm > 0)] = 0
    return displacement, cosine


def simulate_ccre_knockout(
    adata,
    weights,
    out_dir,
    *,
    targets=None,
    scenario_mode="independent",
    combinations=None,
    random_repeats=0,
    group_column=None,
    embedding_key=None,
    frequency=None,
    vocabulary=None,
    layer=None,
    model_config=None,
    device="cuda",
    batch_size=8,
    max_length=8192,
    seed=0,
):
    seed_all(seed)
    data = matrix(adata, vocabulary, layer)
    counts, obs, names = data.X, adata.obs, data.var_names
    infer = encoder(weights, model_config, device, max_length, batch_size)
    original = adata.obsm[embedding_key] if embedding_key else None
    groups = scenarios([] if targets is None else list(dict.fromkeys(targets)), scenario_mode, combinations)
    if not groups:
        raise ValueError("Provide cCRE targets or named combinations.")
    targets = list(dict.fromkeys(v for values in groups.values() for v in values))
    cols = names.get_indexer(targets)
    if (cols < 0).any():
        raise ValueError("Unresolved canonical cCRE: " + ", ".join(t for t, c in zip(targets, cols) if c < 0))
    lookup = dict(zip(targets, (cols + 4).tolist()))
    baseline = sentences(counts, frequencies(counts, frequency), max_length)
    before = infer(baseline) if original is None else original
    output = ad.AnnData(obs=obs.copy(), obsm={"X_original": before})
    target_tokens = set(lookup.values())
    from collections import Counter

    effective = Counter(token for row in baseline for token in row if token in target_tokens)
    accessible = counts[:, cols]
    coverage = pd.DataFrame(
        dict(
            target=targets,
            token_id=cols + 4,
            accessible_cells=accessible.getnnz(axis=0),
            mean_accessibility=np.asarray(accessible.mean(axis=0)).ravel(),
            effective_cells=[effective[lookup[t]] for t in targets],
        )
    )
    coverage["accessible_fraction"] = coverage.accessible_cells / len(obs)
    root = Path(out_dir)
    summaries, labels = [], []
    rng = np.random.default_rng(seed)
    for name, values in batches(groups.items()):
        scenario_type = "joint" if name == "joint" else "single"
        if combinations and name in combinations:
            scenario_type = "custom"
        tokens = {lookup[t] for t in values}
        for repeat in range(random_repeats + 1):
            key = f"X_scenario_{len(labels)}"
            modified, deleted, idx = edit(baseline, tokens, rng if repeat else None)
            after = before.copy()
            if idx:
                after[idx] = infer(modified)
            output.obsm[key] = after
            output.obsm["delta_" + key] = after.astype(np.float32, copy=False) - before
            distance, cosine = paired_effect(before, after)
            number = np.array([len(row) for row in deleted])
            cells = pd.DataFrame(
                dict(
                    cell_id=obs.index,
                    embedding=key,
                    scenario=name,
                    random_repeat=repeat,
                    actual_deletions=number,
                    deleted_token_ids=[json.dumps(row) for row in deleted],
                    euclidean=distance,
                    cosine_distance=cosine,
                )
            )
            cells.to_csv(root / "effects.csv", index=False, mode="a" if labels else "w", header=not labels)
            label = dict(
                embedding=key,
                scenario=name,
                scenario_type=scenario_type,
                targets=values,
                random_repeat=repeat,
                kind="random_control" if repeat else "target_deletion",
            )
            labels.append(label)
            summaries.append(
                dict(
                    **label,
                    affected_cells=len(idx),
                    actual_deletions=int(number.sum()),
                    all_euclidean=describe(distance),
                    affected_euclidean=describe(distance[idx]),
                    all_cosine=describe(cosine),
                    affected_cosine=describe(cosine[idx]),
                )
            )
    output.uns["scenarios_json"] = json.dumps(labels)

    output.write_h5ad(root / "knockout.h5ad")
    coverage.to_csv(root / "coverage.csv", index=False)
    pd.json_normalize(summaries).to_csv(root / "scenarios.csv", index=False)
    if group_column:
        tables = []
        for label, idx in obs.groupby(group_column, observed=True, dropna=False).indices.items():
            sub = accessible[idx]
            n_accessible = sub.getnnz(axis=0)
            tables.append(
                pd.DataFrame(
                    dict(
                        group=label,
                        target=targets,
                        accessible_cells=n_accessible,
                        accessible_fraction=n_accessible / len(idx),
                        mean_accessibility=np.asarray(sub.mean(axis=0)).ravel(),
                    )
                )
            )
        pd.concat(tables).to_csv(root / "group_coverage.csv", index=False)


def encoder(weights, model_config, device, max_length, batch_size):
    config = read_json(model_config) or {}
    model = epiagent.load_model(model_state(weights), device, config=config.get("architecture", config))
    return lambda rows: epiagent.embed(model, rows, device, max_length, batch_size)


def match_states(embeddings, a, b, ot_max_iterations=2_000_000, group="states"):
    from epiagent.utils import match_control_cells

    if (
        not len(a)
        or not len(b)
        or not np.isfinite(embeddings).all()
        or (np.linalg.norm(embeddings, axis=1) == 0).any()
    ):
        raise ValueError("Cosine transport requires nonempty states and finite nonzero embeddings")
    matched, cost, mass = match_control_cells(embeddings, b, a, ot_max_iterations, observe=None, group=group)
    return pd.DataFrame(dict(a_index=matched, b_index=b, cosine_cost=cost, transport_mass=mass))


def mix_pair(a, b, p, capacity, rng):
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("State B mixing proportion must be in [0,1]")
    common = np.intersect1d(a.indices, b.indices, assume_unique=True)
    only_a = np.setdiff1d(a.indices, common, assume_unique=True)
    only_b = np.setdiff1d(b.indices, common, assume_unique=True)
    shared_a, shared_b = np.split(rng.permutation(common), [int(len(common) * (1 - p))])
    total = min(len(only_a) / (1 - p) if p < 1 else np.inf, len(only_b) / p if p > 0 else np.inf)
    chosen = []
    for shared, exclusive, fraction in ((shared_a, only_a, 1 - p), (shared_b, only_b, p)):
        n = min(len(exclusive), int(round(total * fraction)))
        chosen.append(np.concatenate((shared, rng.choice(exclusive, n, replace=False))))
    length = sum(map(len, chosen))
    if length > capacity:
        n_b = round(capacity * len(chosen[1]) / length)
        chosen = [rng.choice(cols, n, replace=False) for cols, n in zip(chosen, (capacity - n_b, n_b))]
    cols = np.concatenate(chosen)
    values = np.concatenate(
        [row.data[np.searchsorted(row.indices, subset)] for row, subset in zip((a, b), chosen)]
    )
    return cols, values, len(chosen[1]), len(common)


def synthetic(counts, ids, pairs, size, proportion, seed, max_length, *, query):
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(query)]))
    size = len(pairs) if size is None else size
    if type(size) is not int or size < 1:
        raise ValueError("Select a positive synthetic population size")
    columns, data, offsets, lineage = [], [], [0], []
    for i in range(size):
        pair = pairs.iloc[i % len(pairs)]
        a, b = int(pair.a_index), int(pair.b_index)
        p = float(rng.uniform()) if proportion is None else proportion
        cols, values, n_b, common = mix_pair(counts[a], counts[b], p, max_length - 2, rng)
        columns.append(cols)
        data.append(values)
        offsets.append(offsets[-1] + len(cols))
        lineage.append(
            dict(
                source_a=ids[a],
                source_b=ids[b],
                a_index=a,
                b_index=b,
                requested=p,
                realized=n_b / len(cols) if len(cols) else np.nan,
                shared_available=common,
                sampled_a=len(cols) - n_b,
                sampled_b=n_b,
            )
        )
    matrix = sparse.csr_matrix(
        (np.concatenate(data), np.concatenate(columns), offsets), shape=(size, counts.shape[1])
    )
    matrix.sort_indices()
    role = "query" if query else "reference"
    return matrix, pd.DataFrame(lineage, index=[f"synthetic-{role}-{i + 1}" for i in range(size)])


def build_cell_state_reference(
    adata,
    weights,
    state_column,
    state_a,
    state_b,
    out_dir,
    *,
    reference_size=None,
    query_size=None,
    query_proportion=None,
    embedding_key=None,
    frequency=None,
    vocabulary=None,
    layer=None,
    model_config=None,
    ot_max_iterations=2_000_000,
    device="cuda",
    batch_size=8,
    max_length=8192,
    seed=0,
):
    seed_all(seed)
    root = Path(out_dir)
    selected = adata[adata.obs[state_column].isin([state_a, state_b])]
    labels = selected.obs[state_column]
    data = matrix(selected, vocabulary, layer)
    counts = data.X
    vector = frequencies(counts, frequency)
    infer = encoder(weights, model_config, device, max_length, batch_size)
    original = selected.obsm[embedding_key] if embedding_key else infer(sentences(counts, vector, max_length))
    pairs = match_states(
        original, np.flatnonzero(labels == state_a), np.flatnonzero(labels == state_b), ot_max_iterations
    )
    pairs["source_a"] = selected.obs_names[pairs.a_index]
    pairs["source_b"] = selected.obs_names[pairs.b_index]
    pairs.to_csv(root / "pairs.csv", index=False)
    source = ad.AnnData(obs=selected.obs.copy(), obsm={"X_original": original})
    source.write_h5ad(root / "source_embeddings.h5ad")
    for query, size, proportion in [(False, reference_size, None), (True, query_size, query_proportion)]:
        if query and size is None and proportion is None:
            continue
        x, obs = synthetic(counts, data.obs_names, pairs, size, proportion, seed, max_length, query=query)
        result = ad.AnnData(x, obs=obs, var=data.var.copy(), uns=dict(state_a=state_a, state_b=state_b))
        if not query:
            result.obsm["X_reference"] = infer(sentences(x, vector, max_length))
        result.write_h5ad(root / ("query.h5ad" if query else "reference.h5ad"))
    if frequency is None:
        np.save(root / "frequency.npy", vector)
