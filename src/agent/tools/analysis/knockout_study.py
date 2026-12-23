"""Scientific artifacts and accepted input relationships for EpiAgent cCRE editing."""

import json
from pathlib import Path

SIMULATE = 'simulate_ccre_knockout'
REFERENCE = 'build_cell_state_reference'
SHIFT = 'analyze_knockout_state_shift'
EVALUATE = 'evaluate_ccre_knockout'
TOOLS = (SIMULATE, REFERENCE, SHIFT, EVALUATE)
DATA = {
    SIMULATE: 'knockout.h5ad',
    REFERENCE: 'reference.h5ad',
    SHIFT: 'scores.h5ad',
    EVALUATE: 'observed.h5ad',
}
TITLES = {
    SIMULATE: {
        'effects.png': 'Paired CLS displacement',
        'coverage.png': 'Target accessibility and effective input presence',
    },
    REFERENCE: {'reference.png': 'Continuous synthetic state reference'},
    SHIFT: {
        'shift.png': 'Paired reference-relative state changes',
        'reference-displacement.png': 'Paired displacement in reference PCA space',
    },
    EVALUATE: {'distances.png': 'Euclidean Wasserstein distances to observed cells'},
}
TABLES = {
    SIMULATE: {
        'cells.tsv.gz': 'Paired deletion and displacement',
        'coverage.tsv.gz': 'Target accessibility and presence',
        'scenarios.tsv.gz': 'Scenario summaries',
    },
    REFERENCE: {
        'pairs.tsv.gz': 'State B to state A transport matches',
        'lineage.tsv.gz': 'Synthetic reference contributions',
    },
    SHIFT: {
        'neighbors.tsv.gz': 'Exact reference neighbors',
        'scores.tsv.gz': 'Paired reference-relative scores',
    },
    EVALUATE: {'evaluation.tsv.gz': 'Exact experimental population comparisons'},
}
PARENTS = {SIMULATE: ('reference',), REFERENCE: (), SHIFT: ('reference', 'knockout'), EVALUATE: ('knockout',)}
PARENT_TOOL = {'reference': REFERENCE, 'knockout': SIMULATE}


def files(tool):
    result = {filename: (label, 'application/gzip') for filename, label in TABLES[tool].items()}
    result['metrics.json'] = ('Scientific summaries and metric definitions', 'application/json')
    if tool in (REFERENCE, SIMULATE):
        result.update(
            {
                'frequency.npy': ('Fixed canonical cCRE frequency denominators', 'application/octet-stream'),
                'population.h5ad': (
                    'Unmodified source population in canonical cCRE order',
                    'application/x-hdf5',
                ),
            }
        )
    if tool == SIMULATE:
        result['targets.tsv.gz'] = ('Selected cCREs and genomic relationships', 'application/gzip')
    if tool == SHIFT:
        result['comparison.h5ad'] = (
            'Paired CLS embeddings in the selected reference context',
            'application/x-hdf5',
        )
        result.update(
            {
                'comparison-' + filename: (title + ' in reference context', 'application/gzip')
                for filename, title in TABLES[SIMULATE].items()
            }
        )
    return result


def parents(tool, options, owners):
    result = {}
    for role in PARENTS[tool]:
        path, sha = options.get(role + '_path'), options.get(role + '_sha256')
        if path is None and sha is None and tool == SIMULATE:
            continue
        if not path or not sha:
            raise ValueError('Select the exact accepted ' + role + ' publication')
        owner = owners[PARENT_TOOL[role]].publication
        owner.verify_publication(path, expected_sha256=sha)
        result[role] = owner.load(path, sha)[0]
    return result


def inherit(options, parent):
    context = parent['provenance']['study_model']
    for key, value in context.items():
        if key in ('device', 'batch_size') and options.get(key) is not None:
            continue
        if options.get(key) is not None and options[key] != value:
            raise ValueError(f'Selected {key} conflicts with the accepted study')
        options[key] = value


def _write_table(frame, root, name):
    frame.to_csv(root / name, sep='\t', index=False, compression='gzip')


def _sentence_digests(rows):
    """Pin the effective ranked tokens of each reference cell for later Query reuse."""
    import hashlib
    import numpy as np

    return np.vstack(
        [
            np.frombuffer(hashlib.sha256(np.asarray(row, dtype='<i4').tobytes()).digest(), dtype=np.uint8)
            for row in rows
        ]
    )


def _select(data, column, value):
    if not column and value is None:
        return data
    if column not in data.obs or value is None:
        raise ValueError('Select a population column and exact value together')
    mask = (data.obs[column] == value).to_numpy()
    if not mask.any():
        raise ValueError('Selected population is empty: ' + str(value))
    return data[mask]


def combine_states(first, second, options):
    import anndata as ad
    import pandas as pd
    from scipy import sparse

    if not first.var_names.equals(second.var_names):
        raise ValueError('State populations have different prepared cCRE axes')
    column = options['state_column']
    obs, matrices = [], []
    for role, data in [('a', first), ('b', second)]:
        label = options['state_' + role] or 'State ' + role.upper()
        if column:
            data = _select(data, column, label)
        if not data.obs_names.is_unique or not data.n_obs:
            raise ValueError('Each state requires unique cell identities and selected cells')
        # A local barcode can legitimately occur in both independent source files.
        obs.append(
            pd.DataFrame(
                dict(source_cell_id=data.obs_names, state=label, source_role=role),
                index=role + ':' + data.obs_names,
            )
        )
        matrices.append(sparse.csr_matrix(data.X))
        options['state_' + role] = label
    options['state_column'] = 'state'
    return ad.AnnData(sparse.vstack(matrices, format='csr'), obs=pd.concat(obs), var=first.var.copy())


def run(
    tool, data, checkpoint, bindings, options, publications, root, provenance, gene_rows, baseline_publication
):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from agent.tools.models import ccre_knockout as ko, epiagent
    from .sequence_prediction import write

    model = None

    def infer(rows):
        nonlocal model
        if model is None:
            model = epiagent.load_model(checkpoint, options['device'], config=options.get('architecture'))
        values = epiagent.embed(
            model, rows, **{k: options[k] for k in ('batch_size', 'max_length', 'device')}, is_random=True
        )
        if values.ndim != 2 or len(values) != len(rows) or not np.isfinite(values).all():
            raise ValueError('Invalid native CLS embeddings')
        return values.astype(np.float32)

    roots = {role: Path(pub['arguments']['output_dir']) for role, pub in publications.items()}
    study = publications.get('reference') or publications.get('knockout')
    if study:
        study_root = Path(study['arguments']['output_dir'])
        weights = np.load(study_root / 'frequency.npy', allow_pickle=False)
    if tool == REFERENCE:
        column, a, b = (options[k] for k in ('state_column', 'state_a', 'state_b'))
        if column not in data.obs or a == b:
            raise ValueError('Select two distinct states from an observed population column')
        data = data[data.obs[column].isin([a, b])]
    if tool == SIMULATE:
        if options['query_kind'] == 'synthetic':
            if not study or data is not None:
                raise ValueError('Select a reference alone for a synthetic Query')
            population = ad.read_h5ad(study_root / 'population.h5ad')
            pairs = pd.read_csv(study_root / 'pairs.tsv.gz', sep='\t')
            counts, obs = ko.synthetic(
                population.X,
                population.obs_names,
                pairs,
                options['query_size'],
                options['mixing_proportion'],
                options['seed'],
                options['max_length'],
                query=True,
            )
            data = ad.AnnData(counts, obs=obs, var=population.var.copy())
        elif options['query_kind'] == 'real' and data is not None:
            data = _select(data, options['population_column'], options['population_value'])
        else:
            raise ValueError('A real Query requires measured cells')
    if data is not None:
        if not data.n_obs and tool != EVALUATE:
            raise ValueError('Select a nonempty population')
        if not data.obs_names.is_unique or not all(data.obs_names):
            raise ValueError('Select a population with unique cell identities')
        counts = ko.measurements(data.X)
    if tool in (REFERENCE, SIMULATE):
        if not study:
            if options['tfidf_mode'] not in ('local', 'global'):
                raise ValueError('Select local or global TF-IDF')
            global_weights = (
                np.load(bindings['frequency']['path'], allow_pickle=False)
                if options['tfidf_mode'] == 'global'
                else None
            )
            weights = ko.frequencies(counts, global_weights)
        np.save(root / 'frequency.npy', weights, allow_pickle=False)
        from agent.tools._file_identity import file_closure

        provenance['frequency_sha256'] = file_closure([root / 'frequency.npy'])[0]['sha256']
        population = ad.AnnData(counts, obs=data.obs.copy(), var=pd.DataFrame(index=data.var_names.copy()))
        provenance['frequency_origin'] = (
            study['provenance']['frequency_origin']
            if study
            else dict(
                mode=options['tfidf_mode'],
                source=provenance['source_sha256'],
                zero_denominator_floor=1.0,
                **(
                    {'state_b_source': provenance['state_b_source']} if 'state_b_source' in provenance else {}
                ),
                population={
                    k: options.get(k)
                    for k in ('state_column', 'state_a', 'state_b', 'population_column', 'population_value')
                    if options.get(k) is not None
                },
            )
        )
    if tool in (SIMULATE, REFERENCE):
        baseline = ko.sentences(counts, weights, options['max_length'])
        prior = None
        if baseline_publication and not options.get('state_b_input_path'):
            prior = _previous_embeddings(
                population, baseline, bindings, baseline_publication, provenance, options
            )
        provenance['prior_ufe_embeddings_reused'] = prior is not None
    if tool == REFERENCE:
        output, metrics = _build_reference(population, weights, options, root, infer, baseline, prior)
    elif tool == SIMULATE:
        output, metrics = _simulate(
            population, weights, options, root, infer, study, provenance, gene_rows, baseline, prior
        )
    else:
        query = ad.read_h5ad(roots['knockout'] / DATA[SIMULATE])
        labels = json.loads(query.uns['scenarios_json'])
        combinations = publications['knockout']['provenance']['scenarios'].get('combinations') or {}
        if isinstance(combinations, str):
            combinations = json.loads(combinations)
        for label in labels:
            if label['scenario'] in combinations:
                label['scenario_type'] = 'custom'
        if tool == SHIFT:
            output, metrics = _analyze_shift(
                query, labels, weights, options, root, infer, publications, roots
            )
        else:
            output, metrics = _evaluate(query, labels, data, counts, weights, options, root, infer)
            provenance['comparable_populations'] = len(metrics['populations'])
    if tool in (REFERENCE, SIMULATE):
        population.write_h5ad(root / 'population.h5ad', compression='gzip')
    from importlib.metadata import version

    configuration = {k: v for k, v in provenance.items() if k not in ('study_model', 'scenarios')}
    configuration.update(
        tfidf_mode=options['tfidf_mode'],
        truncation='native random sampling in rank order, reserving CLS and SEP',
        versions={pkg: version(pkg) for pkg in ('epiagent', 'torch', 'numpy', 'POT', 'faiss-cpu')},
        trained_model_sha256=options.get('trained_model_sha256'),
        parents={role: options[role + '_sha256'] for role in publications},
    )
    if tool == SHIFT:
        provenance['comparison_recomputed'] = metrics['prepared_in_reference_context']
    if study:
        configuration['frequency_sha256'] = study['provenance']['frequency_sha256']
    output.uns['study_provenance_json'] = json.dumps(configuration)
    metrics['provenance'] = configuration
    output.write_h5ad(root / DATA[tool])
    write(root / 'metrics.json', metrics)
    return output.n_obs


def _build_reference(population, weights, options, root, infer, baseline, prior):
    import anndata as ad
    import numpy as np
    from agent.tools.models import ccre_knockout as ko

    column, a, b = (options[k] for k in ('state_column', 'state_a', 'state_b'))
    counts = population.X
    from agent.tools.models import knockout_figures as figures

    labels = population.obs[column]
    original = infer(baseline) if prior is None else prior
    population.obsm['X_original'] = original
    population.obsm['effective_sentence_sha256'] = _sentence_digests(baseline)
    pairs = ko.match_states(original, np.flatnonzero(labels == a), np.flatnonzero(labels == b),
                            options.get('ot_max_iterations', 2_000_000), [str(b), str(a)])
    pairs['source_a'] = population.obs_names[pairs.a_index]
    pairs['source_b'] = population.obs_names[pairs.b_index]
    _write_table(pairs, root, 'pairs.tsv.gz')
    synthetic, obs = ko.synthetic(
        counts,
        population.obs_names,
        pairs,
        options['reference_size'],
        None,
        options['seed'],
        options['max_length'],
        query=False,
    )
    values = infer(ko.sentences(synthetic, weights, options['max_length']))
    output = ad.AnnData(obs=obs, obsm={'X_reference': values})
    _write_table(obs.rename_axis('cell_id').reset_index(), root, 'lineage.tsv.gz')
    output.uns['state_a'], output.uns['state_b'] = a, b
    if figures.fit_projection(output):
        figures.reference(output, a, b, root)
    metrics = dict(
        state_a=a,
        state_b=b,
        state_column=column,
        n_state_a=int((labels == a).sum()),
        n_state_b=int((labels == b).sum()),
        n_pairs=len(pairs),
        synthetic_cells=len(obs),
        matching='uniform cosine EMD, maximum mass A per B',
        label='requested State B contribution',
    )
    return output, metrics


def _same_encoder(left, right):
    return (left.get('encoder') is not None and left['encoder'] == right.get('encoder')
            and left['checkpoint_sha256'] == right['checkpoint_sha256'])


def _simulate(data, weights, options, root, infer, study, provenance, gene_rows, baseline, original):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from agent.tools.models import ccre_knockout as ko

    counts = data.X
    study_root = Path(study['arguments']['output_dir']) if study else None
    if (original is None and study and options['query_kind'] == 'real'
            and _same_encoder(study['provenance'], provenance)
            and study['provenance']['vocabulary_sha256'] == provenance['vocabulary_sha256']):
        source = ad.read_h5ad(study_root / 'population.h5ad', backed='r')
        try:
            indices = source.obs_names.get_indexer(data.obs_names)
            if (
                (indices >= 0).all()
                and 'effective_sentence_sha256' in source.obsm
                and np.array_equal(
                    source.obsm['effective_sentence_sha256'][indices], _sentence_digests(baseline)
                )
            ):
                original = source.obsm['X_original'][indices]
        finally:
            source.file.close()
    output, coverage, cells, summaries = ko.simulate(
        counts, data.obs, data.var_names, weights, options, infer, original=original, baseline=baseline
    )
    coverage['group_accessibility_json'] = '{}'
    group = options.get('group_column')
    if group:
        if group not in data.obs:
            raise ValueError('Select an existing accessibility grouping column')
        columns = data.var_names.get_indexer(coverage.target)
        summaries_by_target = [{} for _ in columns]
        for label, idx in data.obs.groupby(group, observed=True).indices.items():
            part = counts[idx][:, columns]
            for record, n, mean in zip(
                summaries_by_target, part.getnnz(axis=0), np.asarray(part.mean(axis=0)).ravel()
            ):
                record[str(label)] = dict(
                    n_cells=len(idx), accessible_fraction=float(n / len(idx)), mean=float(mean)
                )
        coverage['group_accessibility_json'] = [json.dumps(record) for record in summaries_by_target]
    _write_table(coverage, root, 'coverage.tsv.gz')
    _write_table(cells, root, 'cells.tsv.gz')
    _write_table(pd.json_normalize(summaries), root, 'scenarios.tsv.gz')
    targets = pd.DataFrame(gene_rows) if gene_rows else coverage[['target']].copy()
    targets = targets[targets.target.isin(coverage.target)]
    if set(targets.target) != set(coverage.target):
        raise ValueError('Selected target is outside the gene candidate list')
    _write_table(targets, root, 'targets.tsv.gz')
    from agent.tools.models import knockout_figures as figures

    figures.coverage(coverage, data.n_obs, group, root)
    figures.effects(cells, summaries, root)
    metrics = dict(
        scenarios=summaries,
        query_kind=options['query_kind'],
        baseline_reused=original is not None,
        coverage=coverage.drop(columns=['group_accessibility_json']).to_dict('records'),
        frequency=provenance['frequency_origin'],
        rank='descending measured signal / fixed frequency, canonical index tie break',
    )
    return output, metrics


def _analyze_shift(query, labels, weights, options, root, infer, publications, roots):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from agent.tools.models import ccre_knockout as ko

    study = publications['reference']
    previous = publications['knockout']['provenance']
    reference = study['provenance']
    if previous['vocabulary_sha256'] != reference['vocabulary_sha256']:
        raise ValueError('A compatible comparison requires a shared canonical cCRE vocabulary')
    compatible = (_same_encoder(previous, reference) and previous['frequency_sha256'] == reference['frequency_sha256']
                  and previous['max_length'] == reference['max_length'])
    if not compatible:
        pop = ad.read_h5ad(roots['knockout'] / 'population.h5ad')
        replay = dict(previous['scenarios'], max_length=options['max_length'])
        # Only the ordered scenario list pins original RNG consumption; manifest dictionaries are sorted.
        groups = {label['scenario']: label['targets'] for label in labels if label['random_repeat'] == 0}
        query, coverage, cells, summaries = ko.simulate(
            ko.measurements(pop.X), pop.obs, pop.var_names, weights, replay, infer, groups=groups
        )
        labels = json.loads(query.uns['scenarios_json'])
        _write_table(coverage, root, 'comparison-coverage.tsv.gz')
        _write_table(cells, root, 'comparison-cells.tsv.gz')
        _write_table(pd.json_normalize(summaries), root, 'comparison-scenarios.tsv.gz')
        comparison = dict(
            source_knockout=options['knockout_sha256'],
            reference=options['reference_sha256'],
            seed=replay['seed'],
            encoder=reference.get('encoder'),
            **{k: reference[k] for k in ('frequency_sha256', 'checkpoint_sha256', 'max_length', 'vocabulary_sha256')},
        )
        query.uns['comparison_context_json'] = json.dumps(comparison)
        query.write_h5ad(root / 'comparison.h5ad')
    ref = ad.read_h5ad(roots['reference'] / DATA[REFERENCE])
    inputs = {key: query.obsm[key] for key in ('X_original', *(v['embedding'] for v in labels))}
    scores = ko.state_scores(ref.obsm['X_reference'], ref.obs.requested, inputs, options['k'])
    before = scores['X_original'][0]
    tables, neighbors, records = [], [], []
    output = ad.AnnData(obs=query.obs.copy())
    for key, (score, idx, dist) in scores.items():
        neighbors.append(
            pd.DataFrame(
                dict(
                    embedding=key,
                    cell_id=np.repeat(query.obs_names, len(idx[0])),
                    rank=np.tile(np.arange(idx.shape[1]) + 1, len(idx)),
                    reference_id=ref.obs_names[idx.ravel()],
                    squared_l2=dist.ravel(),
                )
            )
        )
    for label in labels:
        key = label['embedding']
        after = scores[key][0]
        delta = after - before
        output.obsm[key] = np.column_stack([before, after, delta])
        tables.append(
            pd.DataFrame(
                dict(
                    cell_id=query.obs_names,
                    scenario=label['scenario'],
                    random_repeat=label['random_repeat'],
                    before=before,
                    after=after,
                    change=delta,
                )
            )
        )
        records.append(
            dict(**label, before=ko.describe(before), after=ko.describe(after), change=ko.describe(delta))
        )
    output.uns['columns'] = ['before', 'after', 'change']
    output.uns['scenarios_json'] = json.dumps(labels)
    frame = pd.concat(tables)
    _write_table(frame, root, 'scores.tsv.gz')
    _write_table(pd.concat(neighbors), root, 'neighbors.tsv.gz')
    from agent.tools.models import knockout_figures as figures

    a, b = (study['arguments'].get('state_' + side) or 'State ' + side.upper() for side in ('a', 'b'))
    figures.shifts(frame, labels, a, b, root)
    if figures.projection_available(ref):
        figures.displacement(ref, inputs, labels, a, b, root)
    metrics = dict(
        scenarios=records,
        k_requested=options['k'],
        k_effective=min(options['k'], ref.n_obs),
        prepared_in_reference_context=not compatible,
        knockout_evidence=(
            dict(context=comparison, coverage=coverage.to_dict('records'), scenarios=summaries)
            if not compatible
            else dict(accepted_knockout_sha256=options['knockout_sha256'])
        ),
        coordinate='mean requested State B fraction of Euclidean nearest reference neighbors',
    )
    return output, metrics


def _evaluate(query, labels, data, counts, weights, options, root, infer):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from agent.tools.models import ccre_knockout as ko

    mapping = options['observed_populations']
    if isinstance(mapping, str):
        mapping = json.loads(mapping)
    if not isinstance(mapping, dict) or not mapping or set(mapping) - {l['scenario'] for l in labels}:
        raise ValueError('Map selected knockout scenarios to measured perturbation populations')
    col, context = options['observed_column'], options['context_column']
    if col not in data.obs:
        raise ValueError('Select existing experimental populations')
    mask = data.obs[col].isin(mapping.values()).to_numpy()
    obs = data.obs[mask].copy()
    values = (
        infer(ko.sentences(counts[mask], weights, options['max_length']))
        if mask.any()
        else np.empty((0, query.obsm['X_original'].shape[1]), np.float32)
    )
    output = ad.AnnData(obs=obs, obsm={'X_observed': values})
    if context and (context not in query.obs or context not in obs):
        raise ValueError('Select a context column present in both populations')
    rows, unavailable = [], []
    original_distances = {}
    for scenario, observed in mapping.items():
        population = obs[col].eq(observed).fillna(False).to_numpy(dtype=bool)
        groups = [None]
        if context:
            contexts = pd.concat([query.obs[context], obs.loc[population, context]])
            groups = list(pd.unique(contexts.dropna()))
            if contexts.isna().any():
                groups.append(None)
        for group in groups:
            if isinstance(group, np.generic):
                group = group.item()
            unknown = bool(context and group is None)
            left = np.ones(query.n_obs, bool)
            right = population.copy()
            if context:
                left = (
                    query.obs[context].isna() if unknown else query.obs[context].eq(group).fillna(False)
                ).to_numpy(dtype=bool)
                right &= (obs[context].isna() if unknown else obs[context].eq(group).fillna(False)).to_numpy(
                    dtype=bool
                )
            if unknown or not (left.any() and right.any()):
                missing = 'query' if not left.any() else 'observed' if not right.any() else None
                unavailable.append(
                    dict(
                        scenario=scenario,
                        observed_population=observed,
                        context=None if unknown else group,
                        n_query=int(left.sum()),
                        n_observed=int(right.sum()),
                        missing_side=missing,
                        reason='missing_context_label' if unknown else 'missing_population',
                    )
                )
                continue
            budget = options.get('ot_max_iterations', 2_000_000)
            comparison = (observed, group)
            identity = [str(observed), str(group)]
            original = query.obsm['X_original'][left]
            if comparison not in original_distances:
                original_distances[comparison] = ko.wasserstein(original, values[right], budget, identity + ['original'])
            before = original_distances[comparison]
            for label in labels:
                if label['scenario'] == scenario:
                    modified = query.obsm[label['embedding']][left]
                    after = (
                        before
                        if np.array_equal(original, modified)
                        else ko.wasserstein(modified, values[right], budget,
                                            identity + [str(scenario), str(label['random_repeat'])])
                    )
                    rows.append(
                        dict(
                            scenario=scenario,
                            random_repeat=label['random_repeat'],
                            kind='random_control' if label['random_repeat'] else 'target_deletion',
                            context=group,
                            observed_population=observed,
                            n_query=int(left.sum()),
                            n_observed=int(right.sum()),
                            before=before,
                            after=after,
                            change=after - before,
                        )
                    )
    frame = pd.DataFrame(
        rows,
        columns=[
            'scenario',
            'random_repeat',
            'kind',
            'context',
            'observed_population',
            'n_query',
            'n_observed',
            'before',
            'after',
            'change',
        ],
    )
    report = (
        pd.concat(
            [frame.assign(status='calculated'), pd.DataFrame(unavailable).assign(status='unavailable')],
            ignore_index=True,
        )
        if unavailable
        else frame.assign(status='calculated')
    )
    _write_table(report, root, 'evaluation.tsv.gz')
    if rows and options.get('plot', True):
        from .figure_fonts import optional_plot
        with optional_plot(root):
            from agent.tools.models import knockout_figures as figures
            figures.save(figures.distances(frame, labels), root, 'distances.png')
    metrics = dict(
        populations=rows, scenarios=labels,
        unavailable_contexts=unavailable,
        status='evaluated' if rows else 'no_comparable_populations',
        ground_cost='Euclidean in original CLS space',
        weights='uniform empirical',
        observed_column=col,
        context_column=context,
    )
    return output, metrics


def _previous_embeddings(population, baseline, bindings, manifest, provenance, options):
    """Prove equivalent native sequences before using a pre-existing UFE publication."""
    import anndata as ad
    import numpy as np
    from epiagent.preprocessing import global_TFIDF

    old = manifest['provenance']
    # The saved source and preparation establish which measured rows the old native tokenizer saw.
    settings = ('source_sha256', 'measured_source_sha256', 'preparation')
    if not _same_encoder(old, provenance) or any(old.get(key) != provenance[key] for key in settings):
        return None
    resource_pins = {pin['sha256'] for pin in manifest['sources']}
    if any(bindings[k]['sha256'] not in resource_pins for k in ('frequency', 'vocabulary')):
        return None
    prior_length = old.get('max_length')
    if type(prior_length) is not int or (population.X.getnnz(axis=1) > prior_length - 2).any():
        # Historical UFE sampled overlength rows without recording the drawn tokens.
        return None
    old_embedding = ad.read_h5ad(options['baseline_embedding_path'], backed='r')
    try:
        if not old_embedding.obs_names.is_unique or 'X_epiagent' not in old_embedding.obsm:
            return None
        indices = old_embedding.obs_names.get_indexer(population.obs_names)
        if (indices < 0).any():
            return None
        # Reproduce native float32 TF and tokenization's argsort tie behavior in sparse rows.
        tfidf = global_TFIDF(
            ad.AnnData(population.X.astype(np.float32)),
            np.load(bindings['frequency']['path'], allow_pickle=False),
        ).X.tocsr()
        tfidf.eliminate_zeros()
        tfidf.sort_indices()
        for i, expected in enumerate(baseline):
            row = tfidf.getrow(i)
            actual = row.indices[np.argsort(-row.data)] + 4
            if not np.array_equal(actual, expected):
                return None
        values = old_embedding.obsm['X_epiagent'][indices]
        if values.ndim != 2 or len(values) != len(indices) or not np.isfinite(values).all():
            return None
        return values.astype(np.float32)
    finally:
        old_embedding.file.close()
