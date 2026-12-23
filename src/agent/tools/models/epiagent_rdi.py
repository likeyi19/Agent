"""Human reference integration using the EpiAgent notebook's native RDI calls."""
import json
from importlib import metadata

import anndata as ad
import numpy as np
import torch
from .weights import state_dict, human_config
from scipy import sparse
from torch.utils.data import DataLoader

from agent.tools._file_identity import pins
from agent.tools.analysis.model_inputs import write_training
from . import epiagent


def load_model(checkpoint, config, device, *, from_backbone):
    from epiagent.model import EpiAgent_BC
    state = state_dict(checkpoint)
    if from_backbone:
        if not config or 'batch_num' not in config:
            raise ValueError('Supply batch_num for the new batch embedding.')
        if 'batch_embedding.weight' in state:
            raise ValueError('Select a backbone without an existing batch embedding.')
        state['criterion_CCA.pos_weight'] = torch.tensor(1.)
    options = human_config(state, config)
    options['batch_num'] = config['batch_num'] if config and 'batch_num' in config else state['batch_embedding.weight'].shape[0]
    with torch.device('meta'):
        model = EpiAgent_BC(**options, pos_weight_signals=state.get('criterion_SR.pos_weight'))
    if from_backbone:
        model.batch_embedding.to_empty(device='cpu')
        model.batch_embedding.reset_parameters()
        state['batch_embedding.weight'] = model.batch_embedding.weight.detach()
    model.load_state_dict(state, assign=True)
    model._agent_rdi_config = epiagent.architecture(model)
    return model.to(device)


def validate_preprocessed_input(data, vocabulary, resource, assembly):
    from agent.tools.data.model_ccre_matrix import _vocabulary
    if data.uns.get('matrix_semantics', 'native_tfidf') not in ('native_tfidf','unspecified_retained_measurement'):
        raise ValueError('Source measurement differs from declared native TF-IDF')
    if data.uns.get('assembly', assembly) != assembly or resource['assembly'] != assembly:
        raise ValueError('Reference assembly differs from the managed vocabulary')
    if data.X is None or not np.issubdtype(data.X.dtype, np.floating):
        raise ValueError('Preprocessed RDI input requires a floating-point native TF-IDF matrix')
    if not data.var_names.equals(_vocabulary(vocabulary['path'])[1]):
        raise ValueError('Preprocessed RDI input requires the exact ordered human cCRE vocabulary')
    if data.uns.get('vocabulary_sha256', vocabulary['sha256']) != vocabulary['sha256']:
        raise ValueError('Preprocessed reference identifies a different feature vocabulary')


def prepare_sentences(data, frequency, provenance):
    if provenance['preparation'] == 'ordered_native_tfidf':
        provenance['tfidf_frequency_usage'] = 'precomputed_input_frequency_unverified'
        from epiagent.tokenization import tokenization
        tfidf = ad.AnnData(sparse.csr_matrix(data.X), obs=data.obs[[]].copy())
        if 'cell_sentences' in data.obs:
            sentences = data.obs['cell_sentences'].tolist()
            # Notebook releases may order equal TF-IDF values differently across NumPy versions.
            # Verify the supplied sequence against the entire row and preserve its tie ordering.
            for i, encoded in enumerate(sentences):
                tokens = json.loads(encoded) if isinstance(encoded, str) else encoded
                if not isinstance(tokens, list) or not all(type(t) is int and 4 <= t < data.n_vars + 4 for t in tokens):
                    raise ValueError('Invalid cCRE IDs in preprocessed input')
                indices = np.asarray(tokens, dtype=np.int64) - 4
                row = tfidf.X.getrow(i)
                if not np.array_equal(np.sort(indices), np.sort(row.nonzero()[1])):
                    raise ValueError('Supplied sentence differs from accessible cCRE identities')
                if len(indices) and (np.diff(row[:, indices].toarray().ravel()) > 0).any():
                    raise ValueError('Supplied sentence does not follow TF-IDF rank')
        else:
            tokenization(tfidf, num_cCREs=data.n_vars)
            sentences = tfidf.obs['cell_sentences'].tolist()
    else:
        provenance['tfidf_frequency_usage'] = 'applied_managed_frequency'
        tfidf, sentences = epiagent.prepare(data, frequency, continuous=True)
    values = tfidf.X.data
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('EpiAgent requires finite nonnegative native TF-IDF')
    return tfidf, sentences


def _infer(model, sentences, ids, options):
    from epiagent.dataset import TestCellDatasetForRDI, collate_fn_for_RDI_test
    from epiagent.inference import infer_cell_embeddings_for_RDI
    from agent.tools.training_progress import phase
    phase('embedding_inference')
    test = TestCellDatasetForRDI(sentences, max_length=options['max_length'],
        is_random=options.get('is_random',True), batch_ids=ids)
    loader = DataLoader(test, batch_size=options.get('inference_batch_size',options['batch_size']),
                        collate_fn=collate_fn_for_RDI_test)
    np.random.seed(options['seed'])
    integrated = infer_cell_embeddings_for_RDI(model, options['device'], loader)
    if integrated.ndim != 2 or len(integrated) != len(ids) or not np.isfinite(integrated).all():
        raise ValueError('Invalid integrated reference embeddings')
    return integrated


def matching_source(original, input_sha, options, manifest, context):
    """Reuse only the selected training preparation for this exact input and measurement."""
    from agent.tools.analysis.native_gene_activity import population_ancestry

    prior, saved = manifest['arguments'], manifest['training']
    if input_sha != saved['source_sha256'] or any(
            prior.get(k) != options.get(k) for k in ('matrix_semantics', 'assembly')):
        return None
    source = options['input_path']
    measured = saved.get('measured_source_sha256')
    if measured == saved['source_sha256']:
        return source
    if measured and context:
        lineage = population_ancestry(source, saved['source_sha256'], context, n_cells=original.n_obs)
        return next((path for path, sha in lineage if sha == measured), None)


def batch_index(values, classes):
    index = {value:i for i,value in enumerate(classes)}
    if not values.isin(index).all():
        raise ValueError('Reference batches differ from the model batch mapping')
    return index


def reference_embeddings(data, original, checkpoint, frequency, root, options, provenance,
                         bindings, saved, matching_path, include_source):
    batch, classes = options['batch_label'], saved['batches']
    label = options['label_column']
    if label is None and saved.get('label_column') in data.obs:
        label = saved['label_column']
    if label is None and 'cell_type' in data.obs:
        label = 'cell_type'
    if label is not None and label not in data.obs:
        raise ValueError('Missing selected reference label column')
    index = batch_index(data.obs[batch], classes)
    ids = [index[v] for v in data.obs[batch]]
    slot = 'X' if provenance['preparation'] == 'ordered_native_tfidf' else 'X_epiagent_rdi_tfidf'
    if 'epiagent_rdi' in original.uns or set(original.obsm) & {'X_epiagent_rdi','X_epiagent_zero_shot',slot}:
        raise ValueError('Input already contains RDI output representations or provenance')
    if matching_path:
        prepared = ad.read_h5ad(matching_path)
        if not prepared.obs_names.equals(original.obs_names):
            raise ValueError('RDI matching and reference cell order differ')
        sentences = prepared.obs['cell_sentences'].tolist()
        provenance['tfidf_frequency_usage'] = saved['tfidf_frequency_usage']
        if all(saved[k] == options[k] for k in ('seed','max_length','is_random')):
            original.obsm['X_epiagent_zero_shot'] = prepared.obsm['X_epiagent_zero_shot']
            provenance['zero_shot_source'] = 'matching'
    else:
        prepared, sentences = prepare_sentences(data, frequency, provenance)
    if slot != 'X':
        original.obsm[slot] = prepared.X
    if options['zero_shot'] and 'X_epiagent_zero_shot' not in original.obsm:
        include_source(bindings['checkpoint']['path'], bindings['checkpoint']['sha256'])
        base = epiagent.load_model(bindings['checkpoint']['path'], options['device'], config=options.get('backbone_config'))
        original.obsm['X_epiagent_zero_shot'] = epiagent.embed(base, sentences,
            **{k:options[k] for k in ('device','max_length','batch_size','is_random')})
        provenance['zero_shot_source'] = bindings['checkpoint']['sha256']
        del base
    model = load_model(checkpoint, saved['architecture'], options['device'], from_backbone=False)
    if len(classes) != model.batch_embedding.num_embeddings:
        raise ValueError('Batch labels must cover the model batch embedding axis')
    original.obsm['X_epiagent_rdi'] = _infer(model, sentences, ids, options)
    provenance.update(batch_label=batch, inference_batch_size=options['batch_size'], is_random=options['is_random'],
                      tfidf_slot=slot, vocabulary_sha256=bindings['vocabulary']['sha256'],
                      embedding_dim=original.obsm['X_epiagent_rdi'].shape[1])
    original.uns['epiagent_rdi'] = dict(provenance, model_sha256=provenance['checkpoint_sha256'],batch_values=classes)
    original.write_h5ad(root/'reference.h5ad')
    return dict(provenance, label_column=label, architecture=model._agent_rdi_config, model_path=str(checkpoint),
                resources={k:{'sha256':bindings[k]['sha256']} for k in ('vocabulary','frequency')})


def integrate(data, checkpoint, frequency, root, options, provenance, bindings, *, original, train_only=False):
    from epiagent.dataset import CellDatasetForRDI, collate_fn_for_RDI
    from epiagent.train import fine_tune_epiagent_for_RDI
    from epiagent.utils import _rdi_batch_encoder, generate_adata_for_RDI

    batch = options['batch_label']
    label = options['label_column']
    if label is None and 'cell_type' in data.obs:
        label = 'cell_type'
    if batch not in data.obs or label is not None and label not in data.obs:
        raise ValueError('Selected batch or cell type observation column is missing')
    batches = options.get('initial_model', {}).get('batches')
    classes = batches or _rdi_batch_encoder(data.obs[batch]).classes_.tolist()
    index = batch_index(data.obs[batch], classes)
    if any(isinstance(v, str) and not v.strip() or isinstance(v, float) and not np.isfinite(v) for v in classes):
        raise ValueError('RDI batch labels must be finite and nonempty')
    if options['max_length'] < 3:
        raise ValueError('RDI sequence length must include CLS, a cCRE and SEP.')
    keys = ('X_epiagent_zero_shot', 'X_epiagent_rdi')
    tfidf, sentences = prepare_sentences(data, frequency, provenance)
    tfidf.obs = data.obs[[batch]].copy()
    tfidf.obs['cell_sentences'] = sentences
    config = dict(options.get('backbone_config') or {}, batch_num=len(classes))
    device = options['device']
    checkpoint, auxiliary = epiagent.training_weights(checkpoint, options)
    model = load_model(checkpoint, config, device, from_backbone=not batches)
    if options['max_length'] > model._agent_rdi_config['max_rank_embeddings']:
        raise ValueError('RDI sequence length exceeds the model rank capacity.')
    common = dict(batch_size=options['inference_batch_size'], device=device, max_length=options['max_length'])
    zero = epiagent.embed(model, sentences, **common)
    if zero.ndim != 2 or len(zero) != data.n_obs:
        raise ValueError('Unexpected zero-shot embedding dimensions')
    tfidf.obsm[keys[0]] = zero
    from agent.tools.training_progress import phase, observe_trainer, observe_ot
    observe_trainer(model, root)
    phase('preparing_ot')
    budget = options.get('ot_max_iterations', 2_000_000)
    matched = generate_adata_for_RDI(tfidf, keys[0], batch, budget, _observe=observe_ot, _batch_index=index)
    lineage = matched.obs[['source','original_cell_id','original_batch','matched_cell_id','batch_pair','matching_distance',batch]]
    lineage.to_csv(root/'matching.tsv', sep='\t', index_label='training_row')
    dataset = CellDatasetForRDI(matched, matched.obs['cell_sentences'], matched.obs['predicted_cell_sentences'],
        max_length=common['max_length'], alpha_for_CCA=1, is_random=True,
        num_cCRE=data.n_vars, batch_ids=[index[v] for v in matched.obs[batch]])
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True, collate_fn=collate_fn_for_RDI)
    batch_classifier = epiagent.auxiliary_classifier(auxiliary, zero.shape[1], len(classes))
    cuda = torch.device(device).type == 'cuda'
    training = {key:options[key] for key in ('learning_rate','classifier_learning_rate','weight_decay','warmup_steps','save_steps','log_steps')}
    training.update(num_steps=options['steps'], optimizer_fused=cuda)
    from .training_checkpoint import attach
    matching, = pins([root/'matching.tsv'])
    attach(model, options, axes=classes, pairs=matching['sha256'])
    fine_tune_epiagent_for_RDI(model, batch_classifier, loader, device=device, save_dir=str(root),
                               **training)
    model.zero_grad(set_to_none=True)
    phase('saving_checkpoint')
    if not hasattr(model, '_agent_resume'):
        torch.save(model.state_dict(), root/'model.pth')
        torch.save(batch_classifier.state_dict(), root/'classifier.pth')
    record = dict(provenance, model_class='EpiAgent_BC', architecture=model._agent_rdi_config, batch_label=batch, batches=classes,
        batch_mapping=[dict(value=v, index=i) for i,v in enumerate(classes)], label_column=label,
        task='train_rdi_model' if train_only else 'integrate_reference_data', initialized_parameters=[] if batches or provenance.get('checkpoint_parent') else ['batch_embedding.weight'],
        versions={name:metadata.version(name) for name in ('epiagent','torch','numpy','POT','scikit-learn')},
        training_config=training, inference_batch_size=common['batch_size'],
        training_dataset='CellDatasetForRDI', classifier='epiagent.model.classifier',
        classifier_loss='FocalLoss', reconstruction_loss='BCEWithLogitsLoss',
        is_random=True, alpha_for_CCA=1, pos_weight_for_CCA=1, adversarial_coefficient=0.1,
        reconstruction_target='binary_accessibility', weight_decay=options['weight_decay'], requested_iterations=options['steps'],
        matching=dict(cost='cosine', mass='uniform', method='ot.emd', numItermax=budget, selection='row_argmax',
                      gmm_components=2, random_state=0, retained_component='smaller_mean'),
        resources=bindings,
        **model.training_observations)
    if cuda:
        record.update(cuda_device=torch.cuda.get_device_name(device),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    del batch_classifier, dataset, loader, matched
    manifest_sha = write_training(root, record, 'classifier.pth', 'matching.tsv')
    if train_only:
        if provenance['preparation'] == 'ordered_native_tfidf':
            tfidf.X = None
        tfidf.write_h5ad(root/'matching.h5ad')
        return record
    tfidf_slot = 'X' if provenance['preparation'] == 'ordered_native_tfidf' else 'X_epiagent_rdi_tfidf'
    if set((*keys,tfidf_slot)) & original.obsm.keys() or 'epiagent_rdi' in original.uns:
        raise ValueError('Input already contains RDI output representations or provenance')
    original.obsm[keys[0]] = zero
    original.obsm[keys[1]] = _infer(model, sentences, [index[v] for v in data.obs[batch]], options)
    del model
    if cuda:
        torch.cuda.empty_cache()
    original.uns['epiagent_rdi'] = dict(provenance, model_sha256=record['files']['model.pth'],
        model_manifest='training.json', model_manifest_sha256=manifest_sha, batch_label=batch,
        batch_values=classes, inference_batch_size=common['batch_size'], is_random=True)
    original.uns['epiagent_rdi'].update(tfidf_slot=tfidf_slot, vocabulary_sha256=bindings['vocabulary']['sha256'])
    if tfidf_slot != 'X':
        original.obsm[tfidf_slot] = tfidf.X
    original.write_h5ad(root/'reference.h5ad')
    return record
