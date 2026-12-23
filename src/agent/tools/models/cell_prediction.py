"""Prepare supervised labels and publish ordered native classifier and decoder returns."""

from pathlib import Path
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader


def encode_labels(values, classes=None):
    values = list(values)
    if not values or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError('Cell type labels must be nonempty strings for every selected cell')
    if classes:
        index = {label:i for i,label in enumerate(classes)}
        if set(values) - index.keys():
            raise ValueError('Training labels differ from the selected classifier vocabulary.')
        return classes, [index[v] for v in values]
    encoder = LabelEncoder().fit(values)
    return encoder.classes_.tolist(), encoder.transform(values).tolist()


def reference_labels(data, column, table=None, cell_id_column=None):
    if table is None:
        if cell_id_column:
            raise ValueError('A label table is required for a cell ID column')
        return data.obs[column]
    if not cell_id_column:
        raise ValueError('Select the cell identifier column in the label table')
    from agent.tools.analysis.categorical import label_table
    labels = label_table(table, cell_id_column)
    if not data.obs_names.is_unique or not data.obs_names.isin(labels.index).all():
        raise ValueError('Each training cell must match one label-table row by cell identity')
    return labels.loc[data.obs_names, column]


def train_classifier(method, model, sentences, encoded, root, *, max_length, batch_size,
                     device, steps, validation=None, **parameters):
    from dataclasses import asdict
    import inspect
    if method == 'epiagent':
        from epiagent.dataset import CellDatasetForSCA, collate_fn_for_SCA
        from epiagent.train import fine_tune_epiagent_for_SCA
        dataset = CellDatasetForSCA(sentences, encoded, max_length=max_length, is_random=True)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_for_SCA)
        cuda = torch.device(device).type == 'cuda'
        options = inspect.signature(fine_tune_epiagent_for_SCA).bind(model, loader, num_steps=steps,
            device=device, save_dir=str(root), optimizer_fused=cuda, **parameters)
        options.apply_defaults()
        model = fine_tune_epiagent_for_SCA(*options.args, **options.kwargs)
        training_config = {k:v for k,v in options.arguments.items() if k not in ('model','train_dataloader','save_dir')}
    else:
        from epizoo.data.datasets import CellDatasetAnno, collate_fn_anno
        from epizoo.train.annotation import EpiZooAnnotationTrainer, AnnotationTrainConfig
        dataset = CellDatasetAnno(sentences, encoded, max_length=max_length, random_sample=True)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_anno)
        if 'learning_rate' in parameters:
            parameters['lr'] = parameters.pop('learning_rate')
        cfg = AnnotationTrainConfig(output_dir=str(root), device=device, max_steps=steps, **parameters)
        training_config = dict(asdict(cfg), output_dir='.')
        val_loader = None
        if validation is not None:
            val_data = CellDatasetAnno(*validation, max_length=max_length, random_sample=True)
            val_loader = DataLoader(val_data, batch_size=batch_size, collate_fn=collate_fn_anno)
        trainer = EpiZooAnnotationTrainer(model, loader, cfg=cfg, val_loader=val_loader)
        for group in trainer.optimizer.param_groups:
            group.update(fused=trainer.device.type == 'cuda', foreach=False)
        trainer.optimizer_updates = 0
        def observed(*args):
            trainer.optimizer_updates += 1
        trainer.optimizer.register_step_post_hook(observed)
        from agent.tools.training_progress import observe_trainer, trainer_observations
        observe_trainer(trainer, root)
        model = trainer.train()
        model.training_observations = trainer_observations(trainer)
    model._agent_training_config = training_config
    from agent.tools.training_progress import phase
    phase('saving_checkpoint')
    if method == 'epizoo':
        from .epizoo import save_final_weights
        save_final_weights(trainer)
    elif not hasattr(model, '_agent_resume'):
        torch.save(model.state_dict(), root/'model.pth')
    return model


def inference_loader(method, sentences, species, max_length, batch_size):
    if method == 'epiagent':
        from epiagent.dataset import CellDataset, collate_fn
        dataset = CellDataset(sentences, max_length=max_length, is_random=True)
    else:
        from epizoo.data.datasets import InferenceCellDataset, inference_collate_fn as collate_fn
        dataset = InferenceCellDataset(sentences, [int(species == 'mouse')]*len(sentences),
                                       max_length=max_length, random_sample=True)
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)


def annotation_result(source, model, sentences, classes, provenance, *, embeddings, rare_threshold):
    from agent.tools.analysis.categorical import classifier_label_fields
    from .epiagent import classify
    method = provenance['method']
    common = {k:provenance[k] for k in ('device', 'max_length', 'batch_size')}
    if method == 'epiagent':
        result = classify(model, sentences, embeddings=embeddings, rare_threshold=rare_threshold, **common)
    else:
        from epizoo.inference.annotation import predict_cell_types
        from agent.tools.training_progress import observe_inference
        loader = inference_loader(method, sentences, provenance['species'], common['max_length'], common['batch_size'])
        from epizoo.inference.utils import get_input_ids
        result = predict_cell_types(model, observe_inference(loader, cell_count=lambda batch: len(get_input_ids(batch)),
                                                             phase='classification_inference'),
                                    device=common['device'], return_cell_emb=embeddings, show_progress=False)
    from agent.tools.training_progress import phase
    phase('saving_result')
    probs = np.asarray(result['predicted_probabilities'])
    if probs.shape != (source.n_obs, len(classes)) or not np.isfinite(probs).all():
        raise ValueError('Native probability matrix differs from query cells or classifier vocabulary')
    def add(mapping, key, value):
        if key in mapping:
            raise ValueError('Existing annotation field would be overwritten: '+key)
        mapping[key] = value
    for key, prefix in [('predicted_labels','predicted'), ('filtered_labels','filtered')]:
        if key in result:
            idx = np.asarray(result[key])
            if idx.shape != (source.n_obs,) or np.any((idx < 0) | (idx >= len(classes))):
                raise ValueError('Invalid classifier indices')
            add(source.obs, method+'_'+prefix+'_index', idx)
            add(source.obs, method+'_'+prefix+'_cell_type', np.asarray(classes)[idx])
    add(source.obsm, method+'_class_probabilities', probs)
    if embeddings:
        add(source.obsm, 'X_'+method+'_classifier', result['cell_embeddings'])
    label_fields = {field: role for field, role in classifier_label_fields(method).items()
                    if role + '_labels' in result}
    add(source.uns, method+'_classifier', dict(provenance, classes=classes, rare_threshold=rare_threshold,
                                              label_fields=label_fields))
    return source


def imputation_features(data, mode, top_n, features):
    if mode == 'explicit':
        if isinstance(features, str):
            features = [name.strip() for name in features.split(',')]
        if not features or len(set(features)) != len(features):
            raise ValueError('Select distinct cCRE identities')
        positions = data.var_names.get_indexer(features)
        missing = [name for name, idx in zip(features, positions) if idx < 0]
        if missing:
            raise ValueError('Unsupported requested cCREs: '+', '.join(missing))
        return positions
    if features:
        raise ValueError('Choose explicit feature selection for a supplied cCRE list')
    if mode == 'all':
        return np.arange(data.n_vars)
    if mode != 'top' or not 1 <= top_n <= data.n_vars:
        raise ValueError('Select a positive Top N within the supported vocabulary')
    sums = np.asarray(data.X.sum(axis=0, dtype=np.float64)).ravel()
    return np.argsort(-sums, kind='stable')[:top_n]


def reconstruct(path, source, model, data, sentences, provenance, *, mode, top_n, features, embeddings,
                decoder_ccres=None):
    from epiagent.inference import infer_reconstructed_signals
    from epizoo.inference.signals import predict_signals
    from agent.tools.training_progress import observe_batch_writes, phase
    method, batch_size = provenance['method'], provenance['batch_size']
    axis = None
    if method == 'epiagent':
        width = model.signal_decoder.out_features
        if decoder_ccres is not None:
            decoder = pd.Index(decoder_ccres)
            axis = data.var_names.get_indexer(decoder)
            if len(axis) != width or (axis < 0).any() or not decoder.is_unique:
                raise ValueError('Ordered decoder cCREs must match the decoder width and prepared vocabulary.')
        elif width != data.n_vars or width != model.vocab_size - 4:
            raise ValueError('Supply ordered decoder_ccres for a noncanonical EpiAgent decoder.')
    columns = imputation_features(data if axis is None else data[:, axis], mode, top_n, features)
    indices = columns if axis is None else axis[columns]
    output = ad.AnnData(obs=source.obs.copy(), var=data.var.iloc[indices].copy(),
        uns=dict(matrix_semantics='imputed_tfidf', imputation=dict(provenance,
            feature_mode=mode, effective_features=len(indices))))
    output.write_h5ad(path)
    with h5py.File(path, 'r+') as h:
        starts = range(0, data.n_obs, batch_size)
        for start in observe_batch_writes(starts, total=data.n_obs, phase='signal_reconstruction',
                                          cell_count=lambda start: min(batch_size, data.n_obs - start)):
            end = min(start + batch_size, data.n_obs)
            loader = inference_loader(method, sentences[start:end], provenance['species'],
                                      provenance['max_length'], batch_size)
            if method == 'epiagent':
                batch = infer_reconstructed_signals(model, provenance['device'], loader,
                    need_cell_embeddings=embeddings, predicted_cCRE_indices=None if mode == 'all' else columns)
                signals = batch['predicted_signals']
            else:
                batch = predict_signals(model, loader, device=provenance['device'], apply_sigmoid=False,
                    return_cell_emb=embeddings, show_progress=False)
                signals = batch['predicted_signals']
                if mode != 'all':
                    signals = signals[:, indices]
            if signals.shape[1:] != (len(indices),):
                raise ValueError('Native decoder output differs from the selected feature axis.')
            arrays = {'X': signals}
            if embeddings:
                arrays['obsm/X_'+method] = batch['cell_embeddings']
            for key, value in arrays.items():
                if not np.isfinite(value).all() or value.shape[0] != end-start:
                    raise ValueError('Invalid native decoder output')
                if start == 0:
                    ds = h.create_dataset(key, shape=(data.n_obs,value.shape[1]), dtype=value.dtype, chunks=True)
                    ds.attrs.update({'encoding-type':'array','encoding-version':'0.2.0'})
                h[key][start:end] = value
        phase('saving_result')
        from .scientific_figures import imputation
        imputation(data,indices,h['X'],Path(path).parent)
