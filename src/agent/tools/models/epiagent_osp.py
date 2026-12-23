"""Bind a single EpiAgent stimulation contrast to its model and measured cells."""
from importlib import metadata

import anndata as ad
import h5py
import numpy as np
import torch
from .weights import state_dict, human_config
from torch.utils.data import DataLoader

from agent.tools.analysis.cell_representation import OSP_MEASUREMENT as MEASUREMENT
from agent.tools.analysis.model_inputs import write_training
from . import epiagent
from .epiagent_rdi import prepare_sentences


def load_model(checkpoint, config, device, *, from_backbone):
    from epiagent.model import EpiAgent_OSP
    state = state_dict(checkpoint)
    options = human_config(state, config)
    with torch.device('meta'):
        model = EpiAgent_OSP(**options)
    if from_backbone is None:
        from_backbone = 'per_embedding.weight' not in state
    if from_backbone:
        if 'per_embedding.weight' in state:
            raise ValueError('Select a backbone without an existing perturbation embedding.')
        state.pop('criterion_SR.pos_weight', None)
        model.per_embedding.to_empty(device='cpu')
        model.per_embedding.reset_parameters()
        state['per_embedding.weight'] = model.per_embedding.weight.detach()
    model.load_state_dict(state, strict=True, assign=True)
    model._agent_new_condition = from_backbone
    return model.to(device)


def _annotations(obs, column):
    if column is None or column not in obs:
        return [], 0
    labels = [v for v in obs[column] if isinstance(v, str) and v.strip()]
    return sorted(set(labels)), len(labels)


def _signals(data, frequency, options, provenance, bindings):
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


def train(data, checkpoint, frequency, root, options, provenance, bindings, *, prior=None, sources=()):
    from .epiagent_stages import TrainingInputs
    from epiagent.dataset import CellDatasetForOSP, collate_fn_for_OSP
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
    initial = options.get('initial_model', {})
    for key, label in zip(('resting_label','stimulated_label'), labels):
        if initial.get(key, label) != label:
            raise ValueError('Stimulation contrast differs from the starting model.')
    device = options['device']
    checkpoint, auxiliary = epiagent.training_weights(checkpoint, options)
    stages = TrainingInputs(root, prior, provenance, sources)
    model, tfidf, sentences, zero = stages.prepare(data, frequency, options, bindings, 'EpiAgent_OSP',
        lambda _, restored: load_model(restored or checkpoint, options.get('backbone_config'), device,
                                       from_backbone=None if restored is None else False))
    tfidf.obsm['cell_embeddings_zero_shot'] = zero
    from agent.tools.training_progress import observe_trainer
    observe_trainer(model, root)
    budget = options.get('ot_max_iterations', 2_000_000)
    grouping = column if mode == 'cell_type' else None
    saved = stages.matching(budget, mode=mode, condition_column=condition,
                            source=labels[0], target=labels[1], cell_type_column=grouping)
    pairs = None
    if saved is not None:
        table = saved.set_index('original_cell_id', verify_integrity=True)

        def pairs(resting, stimulated):
            selected = table.loc[data.obs_names[resting]]
            targets = data.obs_names.get_indexer(selected.matched_cell_id)
            if not np.isin(targets, stimulated).all():
                raise ValueError('Stored OSP targets differ from the selected group')
            return targets, selected.matching_distance.to_numpy(float), selected.transport_mass.to_numpy(float)

    matched = generate_adata_for_OSP(tfidf, perturbation_label=condition, pre_label=labels[0],
        post_label=labels[1], cell_type_label=grouping, ot_max_iterations=budget,
        _observe=stages.observe, _pairs=pairs)
    rows = matched.obs
    fields = ['original_cell_id', 'matched_cell_id', 'original_condition',
              'target_condition', 'matching_distance', 'transport_mass']
    if column in data.obs and column not in fields:
        fields.append(column)
    if saved is None:
        stages.publish_matches(rows.loc[rows.per_enabled, fields], index_label='training_row')
    dataset = CellDatasetForOSP(matched, rows.cell_sentences, rows.predicted_cell_indices,
        rows[condition], rows.label_for_classification, labels, num_cCRE=data.n_vars, max_length=options['max_length'], is_random=True)
    loader = DataLoader(dataset, batch_size=options['batch_size'], collate_fn=collate_fn_for_OSP, shuffle=True)
    cuda = torch.device(device).type == 'cuda'
    config = dict(num_steps=options['steps'], optimizer_fused=cuda,
                  learning_rate=options['learning_rate'], warmup_steps=options['warmup_steps'],
                  log_steps=options['log_steps'], is_logging=False)
    head = epiagent.auxiliary_classifier(auxiliary, model.config.hidden_size, 2)
    from .training_checkpoint import attach
    if options.get('save_steps') is not None:
        config['save_steps'] = options['save_steps']
    attach(model, options, axes=labels, pairs=rows[fields[:4]].astype(str).values.tolist())
    fine_tune_epiagent_for_OSP(model, head, loader, device=device, save_dir=str(root), **config)
    import inspect
    config.setdefault('save_steps', inspect.signature(fine_tune_epiagent_for_OSP).parameters['save_steps'].default)
    record = dict(provenance, task='train_osp_model', model_class='EpiAgent_OSP', architecture=epiagent.architecture(model),
        per=dict(parameter='per_embedding.weight', shape=list(model.per_embedding.weight.shape), initialization='nn.Embedding' if model._agent_new_condition and not provenance.get('checkpoint_parent') else 'restored', position='add_to_CLS_before_encoder'),
        resources=bindings,
        reference_cell_types=types, reference_annotated_cells=annotated, cell_type_column=column, condition_column=condition,
        resting_label=labels[0], stimulated_label=labels[1], reference_cells=data.n_obs, training_rows=len(rows),
        matching=dict(mode=mode, metric='cosine', marginals='uniform', solver='ot.emd', numItermax=budget,
                      selection='max_mass_per_resting_cell', matches=int(rows.per_enabled.sum())),
        training_config=config, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), classifier='epiagent.model.classifier', classification_loss='FocalLoss',
        classification_weight=0.01, reconstruction_loss='MSELoss', cca_alpha=1,
        requested_iterations=options['steps'], **model.training_observations,
        versions={name:metadata.version(name) for name in ('epiagent','torch','numpy','POT','anndata')})
    if cuda:
        import os
        record['cuda_allocator_config'] = os.environ.get('PYTORCH_ALLOC_CONF', os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))
        record.update(cuda_device=torch.cuda.get_device_name(device), cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    write_training(root, record, 'classifier.pth')
    return record


def predict(data, checkpoint, frequency, root, options, provenance, bindings, saved):
    from agent.tools.training_progress import observe_batch_writes, phase
    from epiagent.dataset import TestCellDatasetForOSP, collate_fn_for_OSP_test
    from epiagent.inference import infer_reconstructed_signals
    if not data.obs_names.is_unique:
        raise ValueError('OSP needs unique Query cell identities')
    column = options['condition_column'] or saved.get('condition_column')
    reference_labels = [saved.get('resting_label'), saved.get('stimulated_label')]
    labels = [options['query_resting_label'] or reference_labels[0] or 'resting',
              options['query_stimulated_label'] or reference_labels[1] or 'stimulated']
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
    reference_complete = 'reference_cells' in saved and saved.get('reference_annotated_cells', saved['reference_cells']) == saved['reference_cells']
    seen = sorted(set(types).intersection(saved.get('reference_cell_types', ())))
    others = sorted(set(types).difference(seen))
    relationship_status = ('unavailable' if not annotated or not saved.get('reference_cell_types', ()) else
                           'partial' if annotated != data.n_obs or (others and not reference_complete) else 'known')
    relationship = dict(status=relationship_status, prediction_types=prediction_types,
                        annotated_prediction_cells=prediction_annotated, unannotated_prediction_cells=query.n_obs-prediction_annotated,
                        seen_types=seen, unseen_types=others if reference_complete else [],
                        unverified_types=[] if reference_complete else others)
    tfidf, sentences = _signals(query, frequency, options, provenance, bindings)
    from .response_summary import verify_scale
    comparable = verify_scale(query, provenance, saved, bindings)
    device = options['device']
    model = load_model(checkpoint, saved['architecture'], device, from_backbone=False)
    provenance.update(query_population=population, condition_column=column if column in data.obs else None,
        query_cell_type_column=type_column if type_column in data.obs else None,
        reference_type_relationship=relationship, query_resting_label=labels[0], query_stimulated_label=labels[1],
        resting_label=reference_labels[0], stimulated_label=reference_labels[1],
        trained_manifest_sha256=options['trained_model_sha256'], base_checkpoint_sha256=saved.get('checkpoint_sha256'),
        parent_optimizer_updates=saved.get('optimizer_updates'), representation='X_epiagent_osp',
        embedding_semantics='Trained OSP encoder CLS for resting sentences with additive PER',
        predicted_cells=query.n_obs, observed_stimulated_cells=int((~resting).sum()), measurement=MEASUREMENT)
    path = root/'predicted.h5ad'
    ad.AnnData(obs=query.obs.copy(), var=query.var.copy()).write_h5ad(path)
    mean = np.zeros(data.n_vars, dtype=np.float64)
    with h5py.File(path, 'r+') as handle:
        output = handle.create_dataset('X', (query.n_obs, data.n_vars), dtype='f4', chunks=True)
        output.attrs.update({'encoding-type':'array','encoding-version':'0.2.0'})
        size = options['batch_size']
        for start in observe_batch_writes(range(0, query.n_obs, size), total=query.n_obs,
                cell_count=lambda i: min(size, query.n_obs-i), phase='conditional_response'):
            batch = sentences[start:start+options['batch_size']]
            dataset = TestCellDatasetForOSP(batch, perturbation_labels=labels, max_length=options['max_length'], is_random=True)
            loader = DataLoader(dataset, batch_size=len(batch), collate_fn=collate_fn_for_OSP_test)
            response = infer_reconstructed_signals(model, device, loader, need_cell_embeddings=True)
            if start == 0:
                conditioned = np.empty((query.n_obs, response['cell_embeddings'].shape[1]), dtype=np.float32)
            conditioned[start:start+len(batch)] = response['cell_embeddings']
            values = response['predicted_signals']
            if values.shape != (len(batch), data.n_vars) or not np.isfinite(values).all():
                raise ValueError('Invalid OSP decoder dimensions or nonfinite predictions')
            output[start:start+len(batch)] = values
            mean += values.sum(axis=0, dtype=np.float64)
    mean /= query.n_obs
    embed_options = dict(device=device, batch_size=options['batch_size'], max_length=options['max_length'], is_random=True)
    baseline = epiagent.embed(model, sentences, phase="resting_embeddings", **embed_options).astype(np.float32, copy=False)
    rest_mean = np.asarray(tfidf.X.mean(axis=0, dtype=np.float64)).ravel() if comparable else None
    del model
    from .osp_figure import draw_prediction
    from .response_summary import describe_change, extremes, overview
    import pandas as pd
    if not tfidf.var_names.equals(query.var_names):
        raise ValueError('Resting measurement and decoder cCRE order differ')
    axis = np.asarray(query.var_names)
    if comparable:
        delta = mean - rest_mean
        largest = extremes(axis, mean, rest_mean, labels[1], 'pooled', query.n_obs)
        overview(root, axis, largest, [(labels[1], delta)],
                 [describe_change(labels[1], 'pooled', query.n_obs, delta)],
                 title=f'Predicted stimulation change · {query.n_obs} resting cells · {len(axis)} cCREs')
        pd.DataFrame(dict(ccre=axis, predicted_mean=mean, measured_resting_mean=rest_mean,
                          predicted_change=delta)).to_csv(root/'changes.tsv.gz', sep='\t', index=False)
    draw_prediction(root, mean, rest_mean)
    provenance.update(state_projection='Not requested', decoder_features=len(axis), query_controls=query.n_obs)
    phase('saving_result')
    from anndata.io import write_elem
    with h5py.File(path, 'r+') as handle:
        write_elem(handle['obsm'], 'X_epiagent_osp', conditioned)
        write_elem(handle['obsm'], 'X_epiagent_resting', baseline)
        write_elem(handle['uns'], 'matrix_semantics', MEASUREMENT)
        write_elem(handle['uns'], 'assembly', 'hg38')
        write_elem(handle['uns'], 'osp_prediction', provenance)
    return query.n_obs
