"""Map a query against the model and fixed embedding from one RDI publication."""
import csv
import gzip
from importlib import metadata
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from agent.tools.analysis.prediction_evaluation import evaluate
from agent.tools.analysis.sequence_prediction import read, write
from . import epiagent, epiagent_rdi


REFERENCE_KEY = 'X_epiagent_rdi'
QUERY_KEY = 'X_epiagent_qdm'
METHODS = {'L2': ('indices_l2', 'squared_l2_distance'), 'cosine': ('indices_cosine', 'cosine_similarity')}


def _reference(manifest, result, label=None):
    training = manifest['training']
    pins = {Path(row['path']).name: row for row in manifest['files']}
    training_pin = pins['training.json']
    if (read(training_pin['path'], training_pin['sha256']) != training
            or training['files']['model.pth'] != result['model_sha256']):
        raise ValueError('RDI training manifest or recorded model hash differs')
    reference = ad.read_h5ad(result['analysis_path'], backed='r')
    try:
        link = reference.uns['epiagent_rdi']
        if (link['model_sha256'] != result['model_sha256']
                or link['model_manifest_sha256'] != training_pin['sha256']):
            raise ValueError('Integrated reference does not belong to the selected RDI model and training manifest')
        if REFERENCE_KEY not in reference.obsm:
            raise ValueError(f'Integrated reference lacks {REFERENCE_KEY}')
        embedding = reference.obsm[REFERENCE_KEY]
        if (embedding.shape != (reference.n_obs, 512) or not np.isfinite(embedding).all()
                or not reference.n_obs or not reference.obs_names.is_unique or not all(reference.obs_names)):
            raise ValueError('Invalid integrated RDI embedding or reference cell identities')
        fields = [label] if label in reference.obs else []
        return ad.AnnData(obs=reference.obs[fields].copy(), obsm={REFERENCE_KEY: embedding}), training_pin['sha256']
    finally:
        reference.file.close()


def _valid_label(value):
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value)


def _neighbors(path, query_ids, details):
    labels = details.get('reference_labels')
    with gzip.open(path, 'wt', newline='', encoding='utf-8') as stream:
        table = csv.writer(stream, delimiter='\t', lineterminator='\n')
        fields = ['query_cell_id', 'metric', 'rank', 'reference_cell_id', 'score_kind', 'score']
        table.writerow(fields + (['reference_label'] if labels is not None else []))
        for row, cell_id in enumerate(query_ids):
            for metric, (index_key, kind) in METHODS.items():
                for rank, (idx, score) in enumerate(zip(details[index_key][row], details[kind][row]), 1):
                    entry = [cell_id, metric, rank, details['reference_cell_ids'][idx], kind, float(score)]
                    table.writerow(entry + ([labels[idx]] if labels is not None else []))


def _figure(joint, reference, query, columns, metrics, root, seed):
    import matplotlib.pyplot as plt
    import scanpy as sc

    labeled = bool(columns)
    fig, axes = plt.subplots(2 if labeled else 1, 2 if labeled else 1,
                             figsize=(14, 10) if labeled else (7, 5), layout='constrained', squeeze=False)
    neighbors = min(15, joint.n_obs - 1)
    if neighbors >= 2:
        sc.pp.neighbors(joint, n_neighbors=neighbors, use_rep=QUERY_KEY, random_state=seed)
        sc.tl.umap(joint, random_state=seed, init_pos='random' if joint.n_obs <= 3 else 'spectral')
        sc.pl.umap(joint, color='source', ax=axes[0,0], title='A   Reference and query', show=False)
    else:
        axes[0,0].text(.1,.5,'Joint UMAP requires at least three cells.')
        axes[0,0].set_axis_off()
    if labeled:
        populations = sorted(reference.unique())
        colors = sc.pl.palettes.default_102
        palette = {label: colors[i % len(colors)] for i,label in enumerate(populations)}
        for ax, (metric, column), letter in zip((axes[0,1],axes[1,0]), columns.items(), ('B','C')):
            if neighbors >= 2:
                joint.obs[metric] = pd.Categorical([*reference, *query.obs[column]], categories=populations)
                sc.pl.umap(joint, color=metric, palette=palette, ax=ax, title=f'{letter}   {metric} label transfer',
                           legend_loc=None, show=False)
            else:
                ax.set_axis_off()
        ax = axes[1,1]
        bottoms = np.zeros(2)
        for label in populations:
            fractions = [metrics['prediction_counts'][metric].get(label, 0) / query.n_obs for metric in columns]
            ax.bar(list(columns), fractions, bottom=bottoms, color=palette[label], label=label)
            bottoms += fractions
        ax.set(ylabel='Fraction of query cells', ylim=(0,1),
               title=f"D   Query composition · {metrics['agreement']:.1%} agreement")
        ax.legend(loc='center left', bbox_to_anchor=(1, .5), fontsize=8)
        if 'L2' in metrics['evaluation']:
            scores = metrics['evaluation']
            fig.supxlabel('Query labels (evaluation only)   ' + '     '.join(
                f"{metric}: accuracy {values['acc']:.1%}" for metric,values in scores.items()))
    fig.savefig(root/'qdm.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return dict(method='Scanpy joint UMAP' if neighbors >= 2 else 'Unavailable: fewer than three cells',
                representation='concatenated 512-dimensional reference and query embeddings',
                n_neighbors=neighbors, seed=seed)


def map_query(data, frequency, root, options, provenance, manifest, result):
    from epiagent.utils import label_transfer_for_QDM

    training = manifest['training']
    label = options['reference_label'] if options['reference_label'] is not None else training['label_column']
    reference, training_sha = _reference(manifest, result, label)
    k = options['k']
    if type(k) is not int or not 1 <= k <= reference.n_obs:
        raise ValueError(f'k must be an integer between 1 and {reference.n_obs}, inclusive')
    if not 3 <= options['max_length'] <= training['architecture']['max_rank_embeddings']:
        raise ValueError('Query sequence length exceeds the supported RDI sequence range')
    original = ad.read_h5ad(options['input_path'])
    if (not original.n_obs or not original.obs_names.is_unique or not all(original.obs_names)
            or not original.obs_names.equals(data.obs_names)):
        raise ValueError('Query requires nonempty, unique cell IDs in original order')
    usable = label in reference.obs and all(_valid_label(v) for v in reference.obs[label])
    if options['reference_label'] is not None and not usable:
        raise ValueError('Selected reference label column is missing or incomplete')
    columns = {metric: f'predicted_label_{metric}_k{k}' for metric in METHODS} if usable else {}
    if QUERY_KEY in original.obsm or 'epiagent_qdm' in original.uns or set(columns.values()) & set(original.obs):
        raise ValueError('Query already contains selected QDM output fields')
    # Track the original schema so generated prediction names cannot become truth.
    original_fields = original.obs.columns

    _, sentences = epiagent_rdi.prepare_sentences(data, frequency, provenance)
    model = epiagent_rdi.load_model(result['model_path'], training['architecture'], options['device'], from_backbone=False)
    np.random.seed(options['seed'])
    inference = {key:options[key] for key in ('batch_size','max_length','is_random','device')}
    values = epiagent.embed(model, sentences, **inference)
    del model
    if values.shape != (original.n_obs, 512) or not np.isfinite(values).all():
        raise ValueError('Invalid ordered query embeddings')
    original.obsm[QUERY_KEY] = values
    # Each population retains its own ID namespace. The combined object carries no accessibility matrix.
    obs = pd.DataFrame({'source':['reference']*reference.n_obs + ['query']*original.n_obs},
                       index=reference.obs_names.append(original.obs_names))
    if usable:
        labels = reference.obs[label].reset_index(drop=True)
        if pd.api.types.is_integer_dtype(labels.dtype):
            labels = labels.astype('category')  # adding missing query rows must preserve exact integer IDs
        labels = labels.reindex(range(len(obs)))
        obs['reference_label'] = labels.array
    joint = ad.AnnData(obs=obs, obsm={QUERY_KEY: np.concatenate([reference.obsm[REFERENCE_KEY], values])})
    mapped = label_transfer_for_QDM(joint, embedding_key=QUERY_KEY, k=k, source_key='source',
        source_values=['reference','query'], cell_type_key='reference_label' if usable else None,
        return_neighbor_details=True)
    details = mapped.uns['epiagent_qdm_neighbors']
    if not mapped.obs_names.equals(original.obs_names) or not np.array_equal(details['reference_cell_ids'],reference.obs_names):
        raise ValueError('Native query or reference row order changed')
    if not usable and label in reference.obs:
        # Keep the observed reference annotations beside their neighbors even when
        # an incomplete column cannot supply a vote for the full population.
        details['reference_labels'] = [v if _valid_label(v) else ''
                                       for v in reference.obs[label]]
    methods = dict(L2='IndexFlatL2: squared_l2_distance', cosine='normalize_L2 + IndexFlatIP: cosine_similarity')
    metrics = dict(n_reference=reference.n_obs, n_query=original.n_obs, k=k, methods=methods,
                   transfer_status='performed' if usable else 'unavailable: reference labels missing or incomplete',
                   prediction_counts={}, evaluation={}, versions={name:metadata.version(name) for name in
                       ('epiagent','faiss-cpu','torch','scanpy','pandas','numpy','scikit-learn','umap-learn')})
    for metric, column in columns.items():
        original.obs[column] = mapped.obs[column]
        metrics['prediction_counts'][metric] = original.obs[column].value_counts().to_dict()

    truth = options['query_truth_label']
    if truth is not None and truth not in original_fields:
        raise ValueError('Selected independent query truth column is missing')
    if not usable:
        reason = 'Reference cell-type labels are unavailable; mapping completed without label transfer.'
    elif truth is None:
        reason = 'No independent query ground-truth label was supplied.'
    elif not all(isinstance(v, str) and v.strip() for v in original.obs[truth]):
        reason = 'The selected query ground-truth column is incomplete or invalid.'
    elif not all(isinstance(v, str) for v in reference.obs[label]):
        reason = 'Classification evaluation requires reference cell-type names.'
    else:
        reason = None
    if reason is not None:
        metrics['evaluation']['unavailable'] = reason
    else:
        for metric, column in columns.items():
            scores = evaluate(original, original, dict(evaluation='classification',
                prediction_label=column, reference_label=truth))
            # Both sides of this evaluation are aligned query rows.
            evaluated = {key:scores[key] for key in ('acc','macro_f1','kappa')}
            undefined = [key for key,value in evaluated.items() if value is None]
            if undefined:
                evaluated['unavailable'] = {key:'Native classification score undefined for this label distribution'
                                            for key in undefined}
            metrics['evaluation'][metric] = dict(evaluated_query_cells=scores['n_cells'], **evaluated)
    if usable:
        metrics['agreement'] = float((original.obs[columns['L2']] == original.obs[columns['cosine']]).mean())
    else:
        metrics['agreement_unavailable'] = metrics['transfer_status']
    _neighbors(root/'neighbors.tsv.gz', original.obs_names, details)
    viz = _figure(joint, reference.obs[label] if usable else None, original, columns, metrics, root, options['seed'])
    # Older accepted A1 publications already record the preparation route.
    reference_frequency = training.get('tfidf_frequency_usage',
        'precomputed_input_frequency_unverified' if training['preparation']=='ordered_native_tfidf' else 'applied_managed_frequency')
    provenance.update(rdi_manifest_sha256=result['manifest_sha256'], reference_sha256=result['analysis_sha256'],
        model_sha256=result['model_sha256'], training_sha256=training_sha, reference_embedding=REFERENCE_KEY,
        query_embedding=QUERY_KEY, architecture=training['architecture'], training_iterations=training['executed_iterations'],
        reference_frequency_usage=reference_frequency, vocabulary_sha256=training['resources']['vocabulary']['sha256'],
        managed_frequency_sha256=training['resources']['frequency']['sha256'], n_reference=reference.n_obs,
        n_query=original.n_obs, k=k, methods=methods, reference_label=label or '', transfer_status=metrics['transfer_status'],
        query_truth_label=truth or '', evaluation=metrics['evaluation'], visualization=viz,
        reference_inference={key:training[key] for key in ('max_length','is_random','seed','inference_batch_size')},
        inference_overrides=options['explicit_inference'],
        inference=dict(inference, seed=options['seed'], batch_ids_supplied=False))
    metrics['provenance'] = provenance
    original.uns['epiagent_qdm'] = provenance
    original.write_h5ad(root/'query.h5ad')
    write(root/'metrics.json', metrics)
