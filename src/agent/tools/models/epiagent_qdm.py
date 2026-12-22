"""Map a query against the model and fixed embedding from one RDI publication."""
import csv
import gzip
from importlib import metadata
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from agent.tools.analysis.categorical import qdm_columns, selected_observations
from agent.tools.analysis.sequence_prediction import read, write
from . import epiagent, epiagent_rdi


REFERENCE_KEY = 'X_epiagent_rdi'
QUERY_KEY = 'X_epiagent_qdm'
METHODS = {'L2': ('indices_l2', 'squared_l2_distance'), 'cosine': ('indices_cosine', 'cosine_similarity')}


def _reference(manifest, result, label=None):
    training_sha = None
    if 'training' in manifest:
        training = manifest['training']
        pin = next(row for row in manifest['files'] if Path(row['path']).name == 'training.json')
        training_sha = pin['sha256']
        if read(pin['path'], training_sha) != training or training['files']['model.pth'] != result['model_sha256']:
            raise ValueError('RDI training manifest or recorded model hash differs')
    import h5py
    from anndata.io import read_elem
    with h5py.File(result['analysis_path'], 'r') as handle:
        link = read_elem(handle['uns/epiagent_rdi'])
        if (link['model_sha256'] != result['model_sha256']
                or link.get('model_manifest_sha256') != training_sha):
            raise ValueError('Integrated reference does not belong to the selected RDI model and training manifest')
        fields = [label] if label in handle['obs'].attrs['column-order'] else []
        obs = selected_observations(handle, fields)
        embedding = read_elem(handle['obsm'][REFERENCE_KEY])
        if embedding.ndim != 2 or len(embedding) != len(obs):
            raise ValueError('Invalid integrated RDI embedding dimensions')
        return ad.AnnData(obs=obs, obsm={REFERENCE_KEY: embedding}), training_sha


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


def _figure(joint, reference, query, columns, root, seed):
    import scanpy as sc
    from .scientific_figures import composition, panels, save, umap_point_size
    neighbors = min(15, joint.n_obs - 1)
    if neighbors >= 2:
        sc.pp.neighbors(joint, n_neighbors=neighbors, use_rep=QUERY_KEY, random_state=seed)
        sc.tl.umap(joint, random_state=seed, init_pos='random' if joint.n_obs <= 3 else 'spectral')
        fig,(ax,) = panels(width=6)
        size = umap_point_size(joint.n_obs)
        sc.pl.umap(joint,color='source',size=size,ax=ax,title='Joint reference and query UMAP',show=False)
        save(fig, root, 'qdm-source.png')
    if columns:
        if neighbors >= 2:
            populations=sorted(reference.unique())
            palette=sc.pl.palettes.default_102
            colors={label:palette[i % len(palette)] for i,label in enumerate(populations)}
            fig,axes=panels(len(columns),width=5)
            for i,(metric,column) in enumerate(columns.items()):
                joint.obs[metric]=pd.Categorical([*reference,*query.obs[column]],categories=populations)
                sc.pl.umap(joint,color=metric,size=size,palette=colors,ax=axes[i],title=metric+' label transfer',
                           legend_loc='right margin' if i==len(columns)-1 else None,show=False)
            save(fig,root,'qdm-transfer.png')
        composition({metric:query.obs[col] for metric,col in columns.items()},root,
                    'qdm-composition.png','Query label-transfer composition')
    return dict(method='Scanpy joint UMAP' if neighbors >= 2 else 'Unavailable: fewer than three cells',
                representation='concatenated reference and query embeddings',
                n_neighbors=neighbors, seed=seed)


def map_query(data, frequency, root, options, provenance, manifest, result):
    from epiagent.utils import label_transfer_for_QDM

    training = manifest.get('reference',manifest.get('training'))
    label = options['reference_label'] if options['reference_label'] is not None else training['label_column']
    reference, training_sha = _reference(manifest, result, label)
    k = options['k']
    original = epiagent_rdi.original_input(data, options, provenance)
    usable = label in reference.obs and all(_valid_label(v) for v in reference.obs[label])
    if options['reference_label'] is not None and not usable:
        raise ValueError('Selected reference label column is missing or incomplete')
    columns = qdm_columns(k) if usable else {}
    if QUERY_KEY in original.obsm or 'epiagent_qdm' in original.uns or set(columns.values()) & set(original.obs):
        raise ValueError('Query already contains selected QDM output fields')
    _, sentences = epiagent_rdi.prepare_sentences(data, frequency, provenance)
    model = epiagent_rdi.load_model(result['model_path'], training['architecture'], options['device'], from_backbone=False)
    np.random.seed(options['seed'])
    inference = {key:options[key] for key in ('batch_size','max_length','is_random','device')}
    values = epiagent.embed(model, sentences, **inference)
    del model
    if values.shape != (original.n_obs, reference.obsm[REFERENCE_KEY].shape[1]) or not np.isfinite(values).all():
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
                   prediction_counts={}, versions={name:metadata.version(name) for name in
                       ('epiagent','faiss-cpu','torch','scanpy','pandas','numpy','scikit-learn','umap-learn')})
    for metric, column in columns.items():
        original.obs[column] = mapped.obs[column]
        metrics['prediction_counts'][metric] = original.obs[column].value_counts().to_dict()

    if usable:
        metrics['agreement'] = float((original.obs[columns['L2']] == original.obs[columns['cosine']]).mean())
    _neighbors(root/'neighbors.tsv.gz', original.obs_names, details)
    viz = _figure(joint, reference.obs[label] if usable else None, original, columns, root, options['seed'])
    # Older accepted A1 publications already record the preparation route.
    reference_frequency = training.get('tfidf_frequency_usage',
        'precomputed_input_frequency_unverified' if training['preparation']=='ordered_native_tfidf' else 'applied_managed_frequency')
    provenance.update(rdi_manifest_sha256=result['manifest_sha256'], reference_sha256=result['analysis_sha256'],
        model_sha256=result['model_sha256'], embedding_dim=values.shape[1], reference_embedding=REFERENCE_KEY,
        query_embedding=QUERY_KEY, architecture=training['architecture'],
        reference_frequency_usage=reference_frequency, vocabulary_sha256=training['resources']['vocabulary']['sha256'],
        managed_frequency_sha256=training['resources']['frequency']['sha256'], n_reference=reference.n_obs,
        n_query=original.n_obs, k=k, methods=methods, reference_label=label or '', transfer_status=metrics['transfer_status'],
        visualization=viz,
        reference_inference={key:training[key] for key in ('max_length','is_random','seed','inference_batch_size')},
        inference_overrides=options['explicit_inference'],
        inference=dict(inference, seed=options['seed'], batch_ids_supplied=False))
    if training_sha:
        provenance.update(training_sha256=training_sha,training_iterations=training['executed_iterations'])
    if training.get('model_source'):
        provenance['model_source'] = training['model_source']
    original.uns['epiagent_qdm'] = provenance
    original.write_h5ad(root/'query.h5ad')
    write(root/'metrics.json', metrics)
