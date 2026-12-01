"""Bind a single EpiAgent stimulation contrast to its model and measured cells."""
from importlib import metadata
from pathlib import Path
import tempfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from agent.tools.analysis.sequence_prediction import write
from . import epiagent
from .epiagent_rdi import prepare_sentences


ARCHITECTURE = dict(vocab_size=1355449, embedding_dim=512, num_layers=18,
                    num_attention_heads=8, max_rank_embeddings=8192)
MEASUREMENT = 'osp_predicted_tfidf'


def load_model(checkpoint, config, device, *, from_backbone):
    from epiagent.model import EpiAgent_OSP
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    losses = {arg: state.get(name+'.pos_weight', False) for arg, name in
              [('pos_weight_for_RLM', 'criterion_RLM'), ('pos_weight_for_CCA', 'criterion_CCA')]}
    with torch.device('meta'):
        model = EpiAgent_OSP(**config, **losses)
    if from_backbone:
        # Only BCE SR has a weight buffer. DI lacks it, RDI has an extra batch embedding.
        if 'criterion_SR.pos_weight' not in state or 'per_embedding.weight' in state:
            raise ValueError('OSP training requires the original pretrained EpiAgent state')
        del state['criterion_SR.pos_weight']
        state['per_embedding.weight'] = torch.nn.Embedding(1, model.config.hidden_size).weight.detach()
    model.load_state_dict(state, strict=True, assign=True)
    model._agent_osp_config = dict(config)
    return model.to(device)


def _annotations(obs, column):
    if column is None or column not in obs:
        return [], 0
    labels = [v for v in obs[column] if isinstance(v, str) and v.strip()]
    return sorted(set(labels)), len(labels)


def _signals(data, frequency, options, provenance, bindings):
    if not 2 <= options['max_length'] <= ARCHITECTURE['max_rank_embeddings']:
        raise ValueError('OSP sequence length must include CLS and SEP and fit the rank embedding')
    external = provenance['preparation'] == 'ordered_native_tfidf'
    method = 'epiagent.preprocessing.global_TFIDF'
    if external:
        supplied = {k: data.uns[k] for k in ('preprocessing', 'frequency_sha256') if k in data.uns}
        expected = dict(preprocessing=method, frequency_sha256=bindings['frequency']['sha256'])
        if any(value != expected[k] for k, value in supplied.items()):
            raise ValueError('Declared TF-IDF preprocessing or frequency differs from the model')
        provenance['supplied_preprocessing_identity'] = supplied
    tfidf, sentences = prepare_sentences(data, frequency, provenance)
    if external and 'frequency_sha256' in supplied:
        provenance['tfidf_frequency_usage'] = 'declared_frequency_matches_managed_identity'
    tfidf.obs = data.obs.copy()
    tfidf.var_names = data.var_names
    tfidf.obs['cell_sentences'] = sentences
    provenance.update(preprocessing='externally_supplied_native_tfidf' if external else method,
                      training_signal='native_tfidf', frequency_sha256=bindings['frequency']['sha256'],
                      vocabulary_sha256=bindings['vocabulary']['sha256'])
    return tfidf, sentences


def train(data, checkpoint, frequency, root, options, provenance, bindings):
    from epiagent.dataset import CellDatasetForOSP, collate_fn_for_OSP
    from epiagent.model import classifier
    from epiagent.train import fine_tune_epiagent_for_OSP
    from epiagent.utils import generate_adata_for_OSP
    column = options['cell_type_column']
    if column is None and 'cell_type' in data.obs:
        column = 'cell_type'
    types, annotated = _annotations(data.obs, column)
    condition = options['condition_column']
    labels = [options['resting_label'], options['stimulated_label']]
    if condition not in data.obs or len(set(labels)) != 2 or set(data.obs[condition]) != set(labels):
        raise ValueError('Select the two observed labels of one reference stimulation contrast')
    mode = options['matching_mode']
    if mode not in ('global', 'cell_type'):
        raise ValueError('Select cell_type or global matching')
    if mode == 'cell_type' and (not column or column not in data.obs):
        raise ValueError('Select the reference cell type column for stratified OT')
    tfidf, sentences = _signals(data, frequency, options, provenance, bindings)
    device = options['device']
    model = load_model(checkpoint, ARCHITECTURE, device, from_backbone=True)
    tfidf.obsm['cell_embeddings_zero_shot'] = epiagent.embed(model, sentences, device=device,
        max_length=options['max_length'], batch_size=options['batch_size'], is_random=False)
    from agent.tools.training_progress import phase, observe_trainer
    observe_trainer(model)
    phase('preparing_ot')
    matched = generate_adata_for_OSP(tfidf, perturbation_label=condition, pre_label=labels[0],
        post_label=labels[1], cell_type_label=column if mode == 'cell_type' else None)
    rows = matched.obs
    fields = ['original_cell_id', 'matched_cell_id', 'original_condition',
              'target_condition', 'matching_distance', 'transport_mass']
    if column in data.obs and column not in fields:
        fields.append(column)
    rows.loc[rows.per_enabled, fields].to_csv(root/'ot_matches.tsv.gz', sep='\t', index_label='training_row')
    dataset = CellDatasetForOSP(matched, rows.cell_sentences, rows.predicted_cell_indices,
        rows[condition], rows.label_for_classification, labels, max_length=options['max_length'])
    loader = DataLoader(dataset, batch_size=options['batch_size'], collate_fn=collate_fn_for_OSP, shuffle=True)
    cuda = torch.device(device).type == 'cuda'
    config = dict(num_steps=options['steps'], optimizer_fused=cuda, offload_optimizer_state=cuda,
                  learning_rate=options['learning_rate'], warmup_steps=options['warmup_steps'],
                  log_steps=options['log_steps'], is_logging=False)
    head = classifier(model.config.hidden_size, 2)
    fine_tune_epiagent_for_OSP(model, head, loader, device=device, save_dir=str(root), **config)
    record = dict(provenance, task='train_osp_model', model_class='EpiAgent_OSP', architecture=ARCHITECTURE,
        per=dict(parameter='per_embedding.weight', shape=[1, 512], initialization='nn.Embedding', position='add_to_CLS_before_encoder'),
        resources={k:{'sha256':v['sha256'], 'size_bytes':v['size_bytes']} for k,v in bindings.items()},
        reference_cell_types=types, reference_annotated_cells=annotated, cell_type_column=column, condition_column=condition,
        resting_label=labels[0], stimulated_label=labels[1], reference_cells=data.n_obs, training_rows=len(rows),
        matching=dict(mode=mode, metric='cosine', marginals='uniform', solver='ot.emd', numItermax=2000000,
                      selection='max_mass_per_resting_cell', matches=int(rows.per_enabled.sum())),
        training_config=config, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), classifier='epiagent.model.classifier', classification_loss='FocalLoss',
        classification_weight=0.01, reconstruction_loss='MSELoss', cca_alpha=1,
        requested_iterations=options['steps'], **model.training_observations,
        versions={name:metadata.version(name) for name in ('epiagent','torch','numpy','POT','anndata')})
    if cuda:
        import os
        record['cuda_allocator_config'] = os.environ.get('PYTORCH_ALLOC_CONF', os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))
        record.update(cuda_device=torch.cuda.get_device_name(device), cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    write(root/'training.json', record)
    return record


def predict(data, checkpoint, frequency, root, options, provenance, bindings, saved):
    from epiagent.dataset import TestCellDatasetForOSP, collate_fn_for_OSP_test
    from epiagent.inference import infer_reconstructed_signals
    if saved['model_class'] != 'EpiAgent_OSP' or saved['architecture'] != ARCHITECTURE:
        raise ValueError('Prediction requires the accepted human OSP model architecture')
    if not data.obs_names.is_unique:
        raise ValueError('OSP needs unique Query cell identities')
    column = options['condition_column'] or saved['condition_column']
    reference_labels = [saved['resting_label'], saved['stimulated_label']]
    labels = [options['query_resting_label'] or reference_labels[0],
              options['query_stimulated_label'] or reference_labels[1]]
    if len(set(labels)) != 2:
        raise ValueError('Select distinct resting and stimulated Query labels for the trained contrast')
    population = options['query_population'] or 'by_condition'
    if population == 'resting_only':
        if options['condition_column'] and column not in data.obs:
            raise ValueError('The selected Query condition column is absent')
        if column in data.obs and not data.obs[column].isin(labels[:1]).all():
            raise ValueError('Resting-only declaration conflicts with observed condition values')
        resting = np.ones(data.n_obs, dtype=bool)
    elif population == 'by_condition':
        if column not in data.obs:
            raise ValueError('Identify the resting population and exact Query labels for the trained contrast')
        selected = data.obs[column].isin(labels)
        if not selected.all():
            if not (options['query_resting_label'] and options['query_stimulated_label']):
                raise ValueError('Explicitly identify both Query condition labels to select a subset of the file')
            provenance['excluded_condition_cells'] = int((~selected).sum())
            data = data[selected]
        resting = (data.obs[column] == labels[0]).to_numpy()
    else:
        raise ValueError('Select resting_only or by_condition')
    if not resting.any():
        raise ValueError('Query requires resting cells')
    query = data[resting]
    type_column = options['cell_type_column'] or saved.get('cell_type_column') or 'cell_type'
    types, annotated = _annotations(data.obs, type_column)
    prediction_types, prediction_annotated = _annotations(query.obs, type_column)
    reference_complete = saved.get('reference_annotated_cells', saved['reference_cells']) == saved['reference_cells']
    seen = sorted(set(types).intersection(saved['reference_cell_types']))
    others = sorted(set(types).difference(seen))
    relationship_status = ('unavailable' if not annotated or not saved['reference_cell_types'] else
                           'partial' if annotated != data.n_obs or (others and not reference_complete) else 'known')
    relationship = dict(status=relationship_status, prediction_types=prediction_types,
                        annotated_prediction_cells=prediction_annotated, unannotated_prediction_cells=query.n_obs-prediction_annotated,
                        seen_types=seen, unseen_types=others if reference_complete else [],
                        unverified_types=[] if reference_complete else others)
    truth_types, truth_annotated = _annotations(data.obs.loc[~resting], type_column)
    tfidf, sentences = _signals(query, frequency, options, provenance, bindings)
    device = options['device']
    model = load_model(checkpoint, saved['architecture'], device, from_backbone=False)
    provenance.update(query_population=population, condition_column=column if column in data.obs else None,
        query_cell_type_column=type_column if type_column in data.obs else None,
        reference_type_relationship=relationship, query_resting_label=labels[0], query_stimulated_label=labels[1],
        resting_label=reference_labels[0], stimulated_label=reference_labels[1],
        trained_manifest_sha256=options['trained_model_sha256'], base_checkpoint_sha256=saved['checkpoint_sha256'],
        parent_optimizer_updates=saved['optimizer_updates'], representation='X_epiagent_osp',
        embedding_semantics='Trained OSP encoder CLS for resting sentences with additive PER',
        evaluation_scope='pooled_query_populations', truth_types=truth_types, annotated_truth_cells=truth_annotated,
        predicted_cells=query.n_obs, truth_cells=int((~resting).sum()), measurement=MEASUREMENT)
    path = root/'predicted.h5ad'
    ad.AnnData(obs=query.obs.copy(), var=query.var.copy()).write_h5ad(path)
    conditioned = []
    mean = np.zeros(data.n_vars, dtype=np.float64)
    with h5py.File(path, 'r+') as handle:
        output = handle.create_dataset('X', (query.n_obs, data.n_vars), dtype='f4', chunks=True)
        output.attrs.update({'encoding-type':'array','encoding-version':'0.2.0'})
        for start in range(0, query.n_obs, options['batch_size']):
            batch = sentences[start:start+options['batch_size']]
            dataset = TestCellDatasetForOSP(batch, perturbation_labels=labels, max_length=options['max_length'], is_random=False)
            loader = DataLoader(dataset, batch_size=len(batch), collate_fn=collate_fn_for_OSP_test)
            response = infer_reconstructed_signals(model, device, loader, need_cell_embeddings=True)
            conditioned.append(response['cell_embeddings'].astype(np.float32))
            values = response['predicted_signals']
            if values.shape != (len(batch), data.n_vars) or not np.isfinite(values).all():
                raise ValueError('Invalid OSP decoder dimensions or nonfinite predictions')
            output[start:start+len(batch)] = values
            mean += values.sum(axis=0, dtype=np.float64)
    mean /= query.n_obs
    conditioned = np.concatenate(conditioned)
    embed_options = dict(device=device, batch_size=options['batch_size'], max_length=options['max_length'], is_random=False)
    baseline = epiagent.embed(model, sentences, **embed_options).astype(np.float32)
    state_vectors = [baseline, conditioned]
    states = ['Observed resting'] * query.n_obs + ['Predicted stimulated'] * query.n_obs
    cell_ids = list(query.obs_names) * 2
    rest_mean = np.asarray(tfidf.X.mean(axis=0, dtype=np.float64)).ravel()
    truth_mean = None
    features = pd.DataFrame()
    evaluation = dict(status='unavailable', reason='No true stimulated Query cells supplied')
    if (~resting).any():
        truth, truth_sentences = _signals(data[~resting], frequency, options, provenance, bindings)
        state_vectors.append(epiagent.embed(model, truth_sentences, **embed_options).astype(np.float32))
        states.extend(['Observed stimulated'] * truth.n_obs)
        cell_ids.extend(truth.obs_names)
        truth_mean = np.asarray(truth.X.mean(axis=0, dtype=np.float64)).ravel()
        evaluation, features = evaluate(tfidf, truth, path, mean, root, rest_mean, truth_mean)
        evaluation.update(evaluation_scope=provenance['evaluation_scope'], query_resting_label=labels[0],
                          query_stimulated_label=labels[1], trained_manifest_sha256=options['trained_model_sha256'],
                          measurement=MEASUREMENT)
        write(root/'metrics.json', evaluation)
    del model
    from .osp_figure import state_projection, draw
    projection = state_projection(state_vectors, states, cell_ids, options['seed'])
    draw(root, projection, mean, rest_mean, truth_mean, features, evaluation)
    provenance.update(evaluation=evaluation, evaluation_status=evaluation['status'],
                      state_projection=projection['method'])
    from anndata.io import write_elem
    with h5py.File(path, 'r+') as handle:
        write_elem(handle['obsm'], 'X_epiagent_osp', conditioned)
        write_elem(handle['obsm'], 'X_epiagent_resting', baseline)
        if truth_mean is not None:
            write_elem(handle['uns'], 'observed_stimulated_embeddings', state_vectors[-1])
        write_elem(handle['uns'], 'osp_state_projection', projection)
        write_elem(handle['uns'], 'matrix_semantics', MEASUREMENT)
        write_elem(handle['uns'], 'assembly', 'hg38')
        write_elem(handle['uns'], 'osp_prediction', provenance)
    return query.n_obs


def evaluate(rest, truth, path, predicted_mean, root, rest_mean, true_mean):
    from agent.tools.analysis.native_matrix import EPISCANPY
    from epiagent.utils import osp_response_metrics
    from scipy.sparse import vstack
    signals = vstack([rest.X, truth.X], format='csr')
    # Features with no measured signal in either group have no DA direction.
    present = np.flatnonzero(signals.getnnz(axis=0))
    scores = np.empty(0)
    indices = np.empty(0, dtype=int)
    if min(rest.n_obs, truth.n_obs) >= 2 and len(present):
        with tempfile.TemporaryDirectory(prefix='osp-da-') as tmp:
            stage = Path(tmp)
            contrast = ad.AnnData(signals[:, present], obs=pd.DataFrame({'condition':pd.Categorical(
                ['rest']*rest.n_obs + ['stim']*truth.n_obs)}, index=rest.obs_names.append(truth.obs_names)),
                var=pd.DataFrame(index=rest.var_names[present]))
            contrast.write_h5ad(stage/'input.h5ad')
            kwargs = dict(groupby='condition', groups=['stim'], reference='rest', omic='ATAC',
                          use_raw=False, n_features=len(present))
            EPISCANPY.native(dict(function_name='tl.rank_features', input_path=str(stage/'input.h5ad'),
                                  kwargs=kwargs), stage, contrast)
            ranked = ad.read_h5ad(stage/'result.h5ad').uns['rank_features_groups']
            indices = rest.var_names.get_indexer(ranked['names']['stim'])
            if (indices < 0).any():
                raise ValueError('Native DA feature identity differs from the decoder axis')
            scores = ranked['scores']['stim']
    with h5py.File(path, 'r') as h:
        metrics, features = osp_response_metrics(predicted_mean, rest_mean, true_mean,
            h['X'], truth.X, indices, scores)
    if len(features):
        features.insert(0, 'ccre', rest.var_names[features['feature_index']])
        features.to_csv(root/'da_ccres.tsv.gz', sep='\t', index=False)
    return metrics, features
