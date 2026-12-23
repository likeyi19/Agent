"""Infer query vectors, map fixed embeddings or prepare a shared population for analysis."""
import csv
import gzip
from importlib import metadata
from hashlib import sha256

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
import pandas as pd

from agent.tools.analysis.categorical import qdm_columns, selected_observations
from agent.tools.analysis.clustering_evaluation import _json_compatible
from agent.tools.analysis.sequence_prediction import write
from agent.tools.analysis.sequence_reference import assembly_labels_match
from agent.tools.data.scatac_reference import species_match
from agent.tools.data.scatac_matrix_contract import canonical
from . import epiagent, epiagent_rdi


REFERENCE_KEY = 'X_epiagent_rdi'
QUERY_KEY = 'X_epiagent_qdm'
METHODS = {'L2': ('indices_l2', 'squared_l2_distance'), 'cosine': ('indices_cosine', 'cosine_similarity')}


def _reference(manifest, result, label=None):
    training_sha = None
    if 'training' in manifest and not result.get('separate_reference'):
        training = manifest['training']
        # Legacy RDI stores this same canonical record in the verified manifest.
        training_sha = sha256(canonical(training)).hexdigest()
        if training['files']['model.pth'] != result['model_sha256']:
            raise ValueError('RDI training manifest or recorded model hash differs')
    with h5py.File(result['analysis_path'], 'r') as handle:
        from agent.tools.analysis.peak_h5ad import inspect
        inspect(handle, require_matrix=False, storage_only=True)
        if 'uns/epiagent_rdi' not in handle:
            raise ValueError('Supply reference model and vocabulary identities or infer reference embeddings.')
        from agent.tools.analysis.model_inputs import preprocessing_identity
        link = _json_compatible(read_elem(handle['uns/epiagent_rdi']))
        link.update(preprocessing_identity(link))
        if (link['model_sha256'] != result['model_sha256']
                or not result.get('separate_reference') and link.get('model_manifest_sha256') != training_sha):
            raise ValueError('Integrated reference does not belong to the selected RDI model and training manifest')
        if label is None:
            record = manifest.get('reference', manifest.get('training', {}))
            label = link.get('label_column', record.get('label_column'))
        fields = [label] if label and label in handle['obs'].attrs['column-order'] else []
        obs = selected_observations(handle, fields)
        embedding = read_elem(handle['obsm'][REFERENCE_KEY])
        if embedding.ndim != 2 or len(embedding) != len(obs):
            raise ValueError('Invalid integrated RDI embedding dimensions')
        return ad.AnnData(obs=obs, obsm={REFERENCE_KEY: embedding}, uns={'epiagent_rdi': link}), training_sha


def _predictions(query):
    return qdm_columns(query['k']).values() if query.get('transfer_status') == 'performed' else ()


def joint_input(path):
    # Coordinates need only the existing vectors, ordered identities and votes.
    from agent.tools.analysis.peak_h5ad import inspect
    with h5py.File(path, 'r') as handle:
        inspect(handle, require_matrix=False, storage_only=True)
        query = read_elem(handle['uns/epiagent_qdm'])
        return ad.AnnData(obs=selected_observations(handle, _predictions(query)),
                          obsm={QUERY_KEY: read_elem(handle['obsm'][QUERY_KEY])},
                          uns={'epiagent_qdm':query})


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


def infer_query(data, original, frequency, options, provenance, checkpoint, config, resources):
    from agent.tools.training_progress import phase
    if QUERY_KEY in original.obsm or 'epiagent_qdm' in original.uns:
        raise ValueError('The query already has QDM results. Select its existing embeddings.')
    sentences = epiagent_rdi.prepare_sentences(data, frequency, provenance)[1]
    phase('loading_model')
    model = epiagent_rdi.load_model(checkpoint, config, options['device'], from_backbone=False)
    np.random.seed(options['seed'])
    inference = {key:options[key] for key in ('batch_size','max_length','is_random','device')}
    values = epiagent.embed(model, sentences, **inference)
    if values.ndim != 2 or len(values) != original.n_obs or not np.isfinite(values).all():
        raise ValueError('Invalid ordered query embeddings')
    original.obsm[QUERY_KEY] = values
    provenance.update(model_sha256=provenance['checkpoint_sha256'], embedding_dim=values.shape[1],
        query_embedding=QUERY_KEY, architecture=model._agent_rdi_config,
        vocabulary_sha256=resources['vocabulary']['sha256'], managed_frequency_sha256=resources['frequency']['sha256'],
        inference_overrides=options['explicit_inference'],
        inference=dict(inference, seed=options['seed'], batch_ids_supplied=False))
    original.uns['epiagent_qdm'] = provenance


def _joint(reference, query, label):
    obs = pd.DataFrame({'source':['reference']*reference.n_obs + ['query']*query.n_obs},
                       index=reference.obs_names.append(query.obs_names))
    if label:
        labels = reference.obs[label].reset_index(drop=True)
        if pd.api.types.is_integer_dtype(labels.dtype):
            labels = labels.astype('category')
        obs['reference_label'] = labels.reindex(range(len(obs))).array
    values = np.concatenate([reference.obsm[REFERENCE_KEY], query.obsm[QUERY_KEY]])
    return ad.AnnData(obs=obs, obsm={QUERY_KEY: values})


def map_query(original, root, options, provenance, manifest, result, prepared=None):
    training = manifest.get('reference', manifest.get('training', {}))
    query = original.uns.get('epiagent_qdm', {})
    if query.get('inference', {}).get('batch_ids_supplied', True):
        raise ValueError('QDM requires unconditioned query embeddings.')
    if not query.get('model_sha256') or query['model_sha256'] != result['model_sha256']:
        raise ValueError('Query embeddings do not match the selected model.')
    layout = options.get('query_task') == 'joint'
    transfer = options.get('transfer_labels', True)
    if options.get('reference_label') and not transfer:
        raise ValueError('A selected transfer label conflicts with mapping only.')
    label = options.get('reference_label') or (query.get('reference_label') if layout else None)
    reference, training_sha = prepared or _reference(manifest, result, label if transfer else '')
    from agent.tools.analysis.model_inputs import preprocessing_identity
    link = reference.uns['epiagent_rdi']
    # The selective reader returns only the resolved annotation, if present.
    if transfer and not label and len(reference.obs.columns):
        label, = reference.obs.columns
    if (not all(species_match(_json_compatible(row.get('species', 'human')), 'human') for row in (query, link))
            or not assembly_labels_match(('hg38', query.get('assembly', 'hg38'), link.get('assembly', 'hg38')))):
        raise ValueError('QDM requires human hg38 embeddings.')
    if not link.get('vocabulary_sha256') or link['vocabulary_sha256'] != query.get('vocabulary_sha256'):
        raise ValueError('Reference and query require the same ordered vocabulary.')
    encoder = link.get('architecture', training.get('architecture', {}))
    query_encoder = query.get('architecture', {})
    for key in ('num_attention_heads', 'use_flash_attn'):
        if key in encoder and key in query_encoder and encoder[key] != query_encoder[key]:
            raise ValueError('Reference and query encoder settings differ.')
    if (link.get('tfidf_frequency_usage') == query.get('tfidf_frequency_usage') == 'applied_managed_frequency'
            and preprocessing_identity(link, training).get('frequency_sha256')
            != query.get('managed_frequency_sha256')):
        raise ValueError('Reference and query TF-IDF frequencies differ.')
    if training.get('batches') and list(link.get('batch_values', ())) != training['batches']:
        raise ValueError('Reference and model batch mappings differ.')
    k = options['k']
    usable = label in reference.obs and all(_valid_label(v) for v in reference.obs[label])
    if options.get('reference_label') and not usable:
        raise ValueError('Selected reference label column is missing or incomplete')
    joint = _joint(reference, original, label if usable else None)
    provenance.update(reference_sha256=result['analysis_sha256'], reference_embedding=REFERENCE_KEY,
        query_embedding=QUERY_KEY, embedding_dim=joint.obsm[QUERY_KEY].shape[1],
        n_reference=reference.n_obs, n_query=original.n_obs, reference_label=label if usable else '',
        reference_frequency_usage=link.get('tfidf_frequency_usage', 'unknown'),
        reference_inference={key:link[key] for key in ('max_length','is_random','seed','inference_batch_size','device') if key in link})
    if result.get('manifest_sha256'):
        provenance['rdi_manifest_sha256'] = result['manifest_sha256']
    if training_sha:
        provenance.update(training_sha256=training_sha, training_iterations=training['executed_iterations'])
    if layout:
        provenance['transfer_status'] = 'joint population'
        if query.get('reference_sha256', result['analysis_sha256']) != result['analysis_sha256']:
            raise ValueError('Select the reference used for these predictions.')
        joint.obs['cell_id'] = joint.obs_names
        joint.obs_names = joint.obs.source + ':' + joint.obs.cell_id
        if not joint.obs_names.is_unique:
            raise ValueError('Duplicate identities within a joint population.')
        if usable and (fields := _predictions(query)):
            if label != query['reference_label']:
                raise ValueError('The selected label differs from the transferred reference annotation.')
            provenance['k'] = int(query['k'])
            for field in fields:
                joint.obs[field] = [*reference.obs[label], *original.obs[field]]
        joint.uns['joint_mapping'] = provenance
        return joint
    if fields := _predictions(query):
        original.obs.drop(columns=fields, errors='ignore', inplace=True)
    columns = qdm_columns(k) if usable else {}
    if set(columns.values()) & set(original.obs):
        raise ValueError('Query already contains selected QDM output fields')
    from epiagent.utils import label_transfer_for_QDM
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
                   transfer_status='performed' if usable else 'unavailable: reference labels missing or incomplete' if transfer else 'not requested',
                   prediction_counts={}, versions={name:metadata.version(name) for name in
                       ('epiagent','faiss-cpu','pandas','numpy')})
    for metric, column in columns.items():
        original.obs[column] = mapped.obs[column]
        metrics['prediction_counts'][metric] = original.obs[column].value_counts().to_dict()

    if usable:
        metrics['agreement'] = float((original.obs[columns['L2']] == original.obs[columns['cosine']]).mean())
    _neighbors(root/'neighbors.tsv.gz', original.obs_names, details)
    provenance.update(k=k, methods=methods, transfer_status=metrics['transfer_status'])
    original.uns['epiagent_qdm'] = provenance
    write(root/'metrics.json', metrics)
    return original


def reuse(original, root, args, options, before, identity):
    import time
    from agent.tools.analysis import cell_representation as owner
    from agent.tools._file_identity import pins, snapshots
    from agent.tools.training_progress import phase

    start = time.monotonic()
    if options['query_task'] == 'infer' or QUERY_KEY not in original.obsm:
        raise ValueError('Select query embeddings for mapping or joint analysis and raw query cells for inference.')
    link = original.uns.get('epiagent_qdm', {})
    query = _json_compatible({key:link[key] for key in ('method','species','assembly','model_sha256',
        'query_embedding','embedding_dim','inference','architecture','vocabulary_sha256','managed_frequency_sha256',
        'tfidf_frequency_usage') if key in link})
    for record, keys in (('inference', ('max_length','is_random','batch_size','seed','device')),
                         ('architecture', ('num_attention_heads','use_flash_attn'))):
        if any(args.get(k) is not None and args[k] != query.get(record, {}).get(k) for k in keys):
            raise ValueError('Inference settings cannot change existing query embeddings.')
    manifest = {}
    path, sha = options['trained_model_path'], options['trained_model_sha256']
    if path:
        publication = owner._model_owner(owner.QDM, path, sha).publication
        manifest, _ = publication.load(path, sha)
        result = publication.result(manifest, path, sha)
        if 'reference' in manifest:
            result['model_sha256'] = manifest['reference']['checkpoint_sha256']
        before.update(snapshots([path]))
    else:
        result = dict(model_sha256=options.get('weights_sha256') or query.get('model_sha256'))
    if reference := options['reference_path']:
        result.update(analysis_path=str(reference), separate_reference=True)
        result.pop('analysis_sha256', None)
    elif result.get('analysis_path'):
        before.update(snapshots([result['analysis_path']]))
    else:
        raise ValueError('Select reference embeddings for mapping.')
    sources = pins(before)
    checksums = {row['path']:row['sha256'] for row in sources}
    if (result.setdefault('analysis_sha256', checksums[result['analysis_path']]) != checksums[result['analysis_path']]
            or manifest and checksums[path] != sha):
        raise ValueError('Selected mapping source changed.')
    provenance = dict(query, query_input_sha256=checksums[str(args['input_path'])], preparation='stored_embeddings')
    output = map_query(original, root, options, provenance, manifest, result)
    phase('saving_result')
    output.write_h5ad(root/'query.h5ad')
    result = dict(status='success', method='epiagent', species='human', n_cells=output.n_obs,
                  runtime_seconds=time.monotonic()-start)
    return owner._publish(owner.QDM, args, identity, result, provenance, before, sources)
