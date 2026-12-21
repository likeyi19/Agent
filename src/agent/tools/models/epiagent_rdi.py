"""Human reference integration using the EpiAgent notebook's native RDI calls."""
import json
from pathlib import Path
from importlib import metadata

import anndata as ad
import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader

from agent.tools._file_identity import file_closure
from agent.tools.analysis.sequence_prediction import write
from . import epiagent


def load_model(checkpoint, config, device, *, from_backbone):
    from epiagent.model import EpiAgent_BC
    weight = torch.tensor(1.)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    losses = {arg:state.get(name+'.pos_weight', False) for arg,name in
              [('pos_weight_for_RLM','criterion_RLM'), ('pos_weight_for_CCA','criterion_CCA')]}
    if not from_backbone:
        losses['pos_weight_signals'] = state.get('criterion_SR.pos_weight')
    if from_backbone:
        losses = dict(pos_weight_for_CCA=weight, pos_weight_for_RLM=weight)
    with torch.device('meta'):
        model = EpiAgent_BC(**config, **losses)
    transfer = model.load_state_dict(state, strict=not from_backbone, assign=True)
    model._agent_rdi_config = config
    if from_backbone:
        if transfer.missing_keys != ['batch_embedding.weight'] or transfer.unexpected_keys:
            raise ValueError(f'Invalid pretrained EpiAgent_BC transfer: {transfer}')
        model.batch_embedding = torch.nn.Embedding(config['batch_num'], model.config.hidden_size)
        model.criterion_CCA.pos_weight = weight
    return model.to(device)


def preprocessed_input(path, vocabulary, resource, assembly):
    from agent.tools.data.model_ccre_matrix import _vocabulary
    data = ad.read_h5ad(path)
    if data.uns.get('matrix_semantics', 'native_tfidf') not in ('native_tfidf','unspecified_retained_measurement'):
        raise ValueError('Source measurement differs from declared native TF-IDF')
    if data.uns.get('assembly', assembly) != assembly or resource['assembly'] != assembly:
        raise ValueError('Reference assembly differs from the managed vocabulary')
    if data.X is None or not np.issubdtype(data.X.dtype, np.floating):
        raise ValueError('Preprocessed RDI input requires a floating-point native TF-IDF matrix')
    if not data.var_names.equals(_vocabulary(vocabulary['path'])[1]):
        raise ValueError('Preprocessed RDI input requires the exact ordered human cCRE vocabulary')
    if data.uns.get('model_resource', resource.get('id')) != resource.get('id'):
        raise ValueError('Preprocessed reference identifies a different resource')
    return data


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
                if not isinstance(tokens, list) or not all(type(t) is int and 4 <= t < 1355449 for t in tokens):
                    raise ValueError('Invalid cCRE IDs in preprocessed input')
                indices = np.asarray(tokens, dtype=np.int64) - 4
                row = tfidf.X.getrow(i)
                if not np.array_equal(np.sort(indices), np.sort(row.nonzero()[1])):
                    raise ValueError('Supplied sentence differs from accessible cCRE identities')
                if len(indices) and (np.diff(row[:, indices].toarray().ravel()) > 0).any():
                    raise ValueError('Supplied sentence does not follow TF-IDF rank')
        else:
            tokenization(tfidf)
            sentences = tfidf.obs['cell_sentences'].tolist()
    else:
        provenance['tfidf_frequency_usage'] = 'applied_managed_frequency'
        tfidf, sentences = epiagent.prepare(data, frequency, continuous=True)
    values = tfidf.X.data
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('EpiAgent requires finite nonnegative native TF-IDF')
    return tfidf, sentences


def original_input(data, options, provenance):
    # Ordered routes already hold the complete source in this private worker.
    if provenance['preparation'] in ('ordered_native_tfidf', 'ordered_cCRE_matrix'):
        return data
    original = ad.read_h5ad(options['input_path'])
    if not original.obs_names.equals(data.obs_names):
        raise ValueError('Prepared cell order differs from input')
    return original


def integrate(data, checkpoint, frequency, root, options, provenance, bindings):
    from epiagent.dataset import (CellDatasetForRDI, TestCellDatasetForRDI, collate_fn_for_RDI,
                                  collate_fn_for_RDI_test)
    from epiagent.inference import infer_cell_embeddings_for_RDI
    from epiagent.model import classifier
    from epiagent.train import fine_tune_epiagent_for_RDI
    from epiagent.utils import _rdi_batch_encoder, generate_adata_for_RDI

    batch = options['batch_label']
    label = options['label_column']
    if label is None and 'cell_type' in data.obs:
        label = 'cell_type'
    if batch not in data.obs or label is not None and label not in data.obs:
        raise ValueError('Selected batch or cell type observation column is missing')
    encoder = _rdi_batch_encoder(data.obs[batch])
    ids = encoder.transform(data.obs[batch].to_numpy())
    classes = encoder.classes_.tolist()
    if any(isinstance(v, str) and not v.strip() or isinstance(v, float) and not np.isfinite(v) for v in classes):
        raise ValueError('RDI batch labels must be finite and nonempty')
    if options['max_length'] > 8192 or options['max_length'] < 3:
        raise ValueError('RDI sequence length must be between 3 and 8192')
    original = original_input(data, options, provenance)
    keys = ('X_epiagent_zero_shot', 'X_epiagent_rdi')
    # Retain native TF-IDF only where X contains a different measurement or axis.
    tfidf_slot = 'X' if provenance['preparation'] == 'ordered_native_tfidf' else 'X_epiagent_rdi_tfidf'
    slots = keys if tfidf_slot == 'X' else (*keys, tfidf_slot)
    if set(slots) & original.obsm.keys() or 'epiagent_rdi' in original.uns:
        raise ValueError('Input already contains RDI output representations or provenance')
    tfidf, sentences = prepare_sentences(data, frequency, provenance)
    tfidf.obs = data.obs[[batch]].copy()
    tfidf.obs['cell_sentences'] = sentences
    config = dict(batch_num=len(classes), vocab_size=1355449, embedding_dim=512, num_layers=18,
                  num_attention_heads=8, max_rank_embeddings=8192)
    device = options['device']
    model = load_model(checkpoint, config, device, from_backbone=True)
    common = dict(batch_size=options['inference_batch_size'], device=device, max_length=options['max_length'])
    zero = epiagent.embed(model, sentences, **common)
    if zero.shape != (data.n_obs, 512):
        raise ValueError('Unexpected zero-shot embedding dimensions')
    tfidf.obsm[keys[0]] = zero
    from agent.tools.training_progress import phase, observe_trainer, observe_ot
    observe_trainer(model, root)
    phase('preparing_ot')
    budget = options.get('ot_max_iterations', 2_000_000)
    matched = generate_adata_for_RDI(tfidf, keys[0], batch, budget, _observe=observe_ot)
    lineage = matched.obs[['source','original_cell_id','original_batch','matched_cell_id','batch_pair','matching_distance',batch]]
    lineage.to_csv(root/'matching.tsv', sep='\t', index_label='training_row')
    dataset = CellDatasetForRDI(matched, matched.obs['cell_sentences'], matched.obs['predicted_cell_sentences'],
        max_length=common['max_length'], alpha_for_CCA=1, is_random=True,
        batch_ids=encoder.transform(matched.obs[batch]).tolist())
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True, collate_fn=collate_fn_for_RDI)
    batch_classifier = classifier(512, len(classes))
    cuda = torch.device(device).type == 'cuda'
    training = {key:options[key] for key in ('learning_rate','classifier_learning_rate','weight_decay','warmup_steps','save_steps','log_steps')}
    training.update(num_steps=options['steps'], optimizer_fused=cuda)
    from .training_checkpoint import attach
    from agent.tools._file_identity import file_sha256
    attach(model, options, axes=classes, pairs=file_sha256(root/'matching.tsv'))
    fine_tune_epiagent_for_RDI(model, batch_classifier, loader, device=device, save_dir=str(root),
                               **training)
    model.zero_grad(set_to_none=True)
    phase('saving_checkpoint')
    if not hasattr(model, '_agent_resume'):
        torch.save(model.state_dict(), root/'model.pth')
        torch.save(batch_classifier.state_dict(), root/'classifier.pth')
    phase('embedding_inference')
    test = TestCellDatasetForRDI(sentences, max_length=common['max_length'], is_random=True, batch_ids=ids.tolist())
    inference_loader = DataLoader(test, batch_size=common['batch_size'], collate_fn=collate_fn_for_RDI_test)
    # Start the final inference from its recorded seed so it can be replayed independently.
    np.random.seed(options['seed'])
    integrated = infer_cell_embeddings_for_RDI(model, device, inference_loader)
    if integrated.shape != (data.n_obs, 512) or not np.isfinite(integrated).all():
        raise ValueError('Invalid integrated reference embeddings')
    original.obsm[keys[0]], original.obsm[keys[1]] = zero, integrated
    record = dict(provenance, architecture=config, batch_label=batch, batches=classes,
        batch_mapping=[dict(value=v, index=i) for i,v in enumerate(classes)], label_column=label,
        task='integrate_reference_data', initialized_parameters=['batch_embedding.weight'],
        versions={name:metadata.version(name) for name in ('epiagent','torch','numpy','POT','scikit-learn')},
        training_config=training, inference_batch_size=common['batch_size'],
        training_dataset='CellDatasetForRDI', classifier='epiagent.model.classifier',
        classifier_loss='FocalLoss', reconstruction_loss='BCEWithLogitsLoss',
        is_random=True, alpha_for_CCA=1, pos_weight_for_CCA=1, adversarial_coefficient=0.1,
        reconstruction_target='binary_accessibility', weight_decay=options['weight_decay'], requested_iterations=options['steps'],
        matching=dict(cost='cosine', mass='uniform', method='ot.emd', numItermax=budget, selection='row_argmax',
                      gmm_components=2, random_state=0, retained_component='smaller_mean'),
        resources={k:{'sha256':v['sha256'], 'size_bytes':v['size_bytes']} for k,v in bindings.items()},
        files={Path(v['path']).name:v['sha256'] for v in file_closure([root/'model.pth',root/'classifier.pth',root/'matching.tsv'])},
        **model.training_observations)
    if cuda:
        record.update(cuda_device=torch.cuda.get_device_name(device),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    del model, batch_classifier, dataset, loader, matched
    if cuda:
        torch.cuda.empty_cache()
    manifest_sha = write(root/'training.json', record)
    original.uns['epiagent_rdi'] = dict(provenance, model_sha256=record['files']['model.pth'],
        model_manifest='training.json', model_manifest_sha256=manifest_sha, batch_label=batch,
        batch_values=classes, inference_batch_size=common['batch_size'], is_random=True)
    original.uns['epiagent_rdi'].update(tfidf_slot=tfidf_slot, vocabulary_sha256=bindings['vocabulary']['sha256'])
    if tfidf_slot != 'X':
        original.obsm[tfidf_slot] = tfidf.X
    original.write_h5ad(root/'reference.h5ad')
    return record
