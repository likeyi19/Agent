"""Paired edits of ranked EpiAgent inputs and continuous synthetic state coordinates."""

import json
import re

import numpy as np
import pandas as pd
from scipy import sparse


def measurements(matrix):
    counts = sparse.csr_matrix(matrix, copy=True)
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError('Expected finite, nonnegative measured accessibility')
    return counts


def frequencies(counts, global_weights=None):
    weights = (
        np.asarray(counts.sum(axis=0, dtype=np.float64)).ravel()
        if global_weights is None
        else np.asarray(global_weights, dtype=np.float64).reshape(-1)
    )
    if weights.shape != (counts.shape[1],) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid frequency weights for the canonical vocabulary')
    return np.where(weights == 0, 1.0, weights)


def sentences(counts, weights, max_length):
    from epiagent.dataset import CellDataset

    if type(max_length) is not int or not 2 <= max_length <= 8192:
        raise ValueError('EpiAgent supports 2 through 8192 tokens including CLS and SEP')
    # Row normalization, positive global scaling and log1p preserve within-cell order.
    # CSR indices are canonical and sorted, including the tie break for equal ranks.
    result = []
    for start, end in zip(counts.indptr[:-1], counts.indptr[1:]):
        columns = counts.indices[start:end]
        scores = counts.data[start:end] / weights[columns]
        row = (columns[np.argsort(-scores, kind='stable')] + 4).tolist()
        if len(row) > max_length - 2:
            # Edits and coverage operate on the effective cCREs without CLS and SEP.
            row = CellDataset([row], max_length=max_length, is_random=True)[0][1:-1].tolist()
        result.append(row)
    return result


def target_list(value):
    """Accept structured coordinates and exact coordinate lists in text."""
    if isinstance(value, str):
        value = value.strip()
        if value.startswith('['):
            value = json.loads(value)
        else:
            value = re.split(r',\s*(?:and\s+)?|\s+and\s+|[\r\n]+', value)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError('Select at least one canonical cCRE coordinate')
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError('Enter nonempty cCRE coordinates')
    values = [item.strip() for item in value]
    if len(set(values)) != len(values):
        raise ValueError('Select distinct cCRE coordinates')
    return values


def scenarios(targets, mode, combinations):
    targets = target_list(targets)
    result = {}
    if mode in ('independent', 'both'):
        result.update((target, [target]) for target in targets)
    if mode in ('joint', 'both') and (len(targets) > 1 or not result):
        result['joint'] = targets
    if mode not in ('independent', 'joint', 'both', 'custom'):
        raise ValueError('Unknown knockout scenario mode')
    if combinations is not None:
        groups = json.loads(combinations) if isinstance(combinations, str) else combinations
        if not isinstance(groups, dict):
            raise ValueError('Supply named target combinations as a JSON object')
        for name, values in groups.items():
            values = target_list(values)
            if (
                not isinstance(name, str)
                or not name.strip()
                or name in result
                or not set(values) <= set(targets)
            ):
                raise ValueError('Each custom scenario needs a unique name and selected targets')
            result[name] = values
    if not result:
        raise ValueError('Select at least one knockout scenario')
    return result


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


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {'n': 0}
    return dict(
        n=int(values.size),
        mean=float(values.mean()),
        median=float(np.median(values)),
        min=float(values.min()),
        max=float(values.max()),
        sd=float(values.std()),
    )


def paired_effect(before, after):
    a = np.asarray(before, dtype=np.float64)
    b = np.asarray(after, dtype=np.float64)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    dot = np.einsum('ij,ij->i', a, b)
    cosine = 1 - np.clip(np.divide(dot, norm, out=np.full(len(a), np.nan), where=norm > 0), -1, 1)
    displacement = np.linalg.norm(b - a, axis=1)
    cosine[(displacement == 0) & (norm > 0)] = 0
    return displacement, cosine


def simulate(counts, obs, names, weights, options, infer, *, original=None, baseline=None, groups=None):
    import anndata as ad

    custom = options.get('combinations')
    if isinstance(custom, str):
        custom = json.loads(custom)
    if groups is None:
        groups = scenarios(options['targets'], options['scenario_mode'], custom)
    targets = list(dict.fromkeys(v for values in groups.values() for v in values))
    cols = names.get_indexer(targets)
    if (cols < 0).any():
        raise ValueError('Unresolved canonical cCRE: ' + ', '.join(t for t, c in zip(targets, cols) if c < 0))
    lookup = dict(zip(targets, (cols + 4).tolist()))
    if baseline is None:
        baseline = sentences(counts, weights, options['max_length'])
    before = infer(baseline) if original is None else original
    output = ad.AnnData(obs=obs.copy(), obsm={'X_original': before})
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
    coverage['accessible_fraction'] = coverage.accessible_cells / len(obs)
    cell_tables, summaries, labels = [], [], []
    repeats = options['random_repeats']
    if type(repeats) is not int or repeats < 0:
        raise ValueError('Random repeat count must be a nonnegative integer')
    rng = np.random.default_rng(options['seed'])
    for name, values in groups.items():
        scenario_type = 'joint' if name == 'joint' else 'single'
        if custom and name in custom:
            scenario_type = 'custom'
        tokens = {lookup[t] for t in values}
        for repeat in range(repeats + 1):
            key = f'X_scenario_{len(labels)}'
            modified, deleted, idx = edit(baseline, tokens, rng if repeat else None)
            after = before.copy()
            if idx:
                after[idx] = infer(modified)
            output.obsm[key] = after
            output.obsm['delta_' + key] = after.astype(np.float32) - before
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
            cell_tables.append(cells)
            label = dict(
                embedding=key,
                scenario=name,
                scenario_type=scenario_type,
                targets=values,
                random_repeat=repeat,
                kind='random_control' if repeat else 'target_deletion',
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
    output.uns['scenarios_json'] = json.dumps(labels)
    return output, coverage, pd.concat(cell_tables, ignore_index=True), summaries


def check_transport_memory(n, m, *, matching):
    # POT materializes a float64 ground-cost matrix; matching returns a dense
    # float64 plan as well. This lower bound deliberately excludes solver workspace.
    from agent.tools._native_process import _resource_limits

    _, available, _ = _resource_limits()
    required = n * m * 8 * (2 if matching else 1)
    if required > available:
        raise ValueError(
            f'Exact transport of {n} by {m} cells requires at least {required} bytes '
            'for dense matrices. Select representative populations or increase worker memory.'
        )


def match_states(embeddings, a, b, ot_max_iterations=2_000_000, group='states'):
    from agent.tools.training_progress import observe_ot
    from epiagent.utils import match_control_cells

    if (
        not len(a)
        or not len(b)
        or not np.isfinite(embeddings).all()
        or (np.linalg.norm(embeddings, axis=1) == 0).any()
    ):
        raise ValueError('Cosine transport requires nonempty states and finite nonzero embeddings')
    check_transport_memory(len(a), len(b), matching=True)
    matched, cost, mass = match_control_cells(embeddings, b, a, ot_max_iterations, observe=observe_ot, group=group)
    return pd.DataFrame(dict(a_index=matched, b_index=b, cosine_cost=cost, transport_mass=mass))


def mix_pair(a, b, p, capacity, rng):
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('State B mixing proportion must be in [0,1]')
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
        raise ValueError('Select a positive synthetic population size')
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
    role = 'query' if query else 'reference'
    return matrix, pd.DataFrame(lineage, index=[f'synthetic-{role}-{i + 1}' for i in range(size)])


def state_scores(reference, proportions, query, k):
    import faiss

    if type(k) is not int or k < 1 or not len(reference):
        raise ValueError('State scoring requires a positive k and a nonempty reference')
    index = faiss.IndexFlatL2(reference.shape[1])
    index.add(np.ascontiguousarray(reference, dtype=np.float32))

    def score(values):
        d, indices = index.search(np.ascontiguousarray(values, dtype=np.float32), min(k, len(reference)))
        return np.asarray(proportions)[indices].mean(axis=1), indices, d

    return {key: score(values) for key, values in query.items()}


def wasserstein(query, observed, ot_max_iterations=2_000_000, group='observed'):
    from agent.tools.training_progress import observe_ot
    from epiagent.utils import _transport, OptimalTransportError
    import ot

    check_transport_memory(len(query), len(observed), matching=False)
    cost = ot.dist(
        np.asarray(query, dtype=np.float64), np.asarray(observed, dtype=np.float64), metric='euclidean'
    )
    value, info = _transport(ot.emd2, ot.unif(len(query)), ot.unif(len(observed)), cost,
                             ot_max_iterations, observe_ot, group, None)
    if info['warning'] or not np.isfinite(value):
        raise OptimalTransportError('Exact experimental transport failed: ' + str(info['warning']))
    return float(value)
