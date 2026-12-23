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
from agent.tools.training_progress import phase, observe_inference
from agent.tools.analysis.model_inputs import write_training
from agent.tools.analysis.sequence_reference import assembly_labels_match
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
    from agent.tools.analysis.model_inputs import preprocessing_identity
    data.uns.update(preprocessing_identity(data.uns))
    if data.uns.get('matrix_semantics', 'native_tfidf') not in ('native_tfidf','unspecified_retained_measurement'):
        raise ValueError('Source measurement differs from declared native TF-IDF')
    if not assembly_labels_match((data.uns.get('assembly', assembly), assembly, resource['assembly'])):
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
    test = TestCellDatasetForRDI(sentences, max_length=options['max_length'],
        is_random=options.get('is_random',True), batch_ids=ids)
    loader = DataLoader(test, batch_size=options.get('inference_batch_size',options['batch_size']),
                        collate_fn=collate_fn_for_RDI_test)
    np.random.seed(options['seed'])
    integrated = infer_cell_embeddings_for_RDI(model, options['device'],
        observe_inference(loader, cell_count=lambda batch: len(batch[0]), phase='integrated_embeddings'))
    if integrated.ndim != 2 or len(integrated) != len(ids) or not np.isfinite(integrated).all():
        raise ValueError('Invalid integrated reference embeddings')
    return integrated


def matching_source(original, input_sha, options, manifest, context):
    """Reuse only the selected training preparation for this exact input and measurement."""
    from agent.tools.analysis.native_gene_activity import population_ancestry

    prior, saved = manifest['arguments'], manifest['training']
    if (input_sha != saved['source_sha256'] or prior.get('matrix_semantics') != options.get('matrix_semantics')
            or not assembly_labels_match((prior.get('assembly'), options.get('assembly')))):
        return None
    source = options['input_path']
    measured = saved.get('measured_source_sha256')
    if measured == saved['source_sha256']:
        return source
    if measured and context:
        lineage = population_ancestry(source, saved['source_sha256'], context, n_cells=original.n_obs)
        return next((path for path, sha in lineage if sha == measured), None)


def linked_matching(context, path, sha):
    # Only an accepted reference can identify a local training file. Uploaded
    # H5AD metadata describes the science and never supplies filesystem paths.
    from pathlib import Path
    if context is None:
        return None
    manifests = [p.description.get('manifest', {}) for p in context.proofs.values()]
    manifests.extend(a['record'].get('resources', {}).get('manifest_identity', {}) for a in context.accepted.values())
    for manifest in manifests:
        if 'reference' not in manifest or 'matching_sha256' not in manifest['reference']:
            continue
        initial = manifest['reference'].get('initial_encoder')
        if initial and any(f['path'] == str(path) and f['sha256'] == sha for f in manifest['files']):
            for row in manifest['sources']:
                if row['sha256'] == manifest['reference']['matching_sha256'] and Path(row['path']).is_file():
                    return row, initial


def batch_index(values, classes):
    index = {value:i for i,value in enumerate(classes)}
    if not values.isin(index).all():
        raise ValueError('Reference batches differ from the model batch mapping')
    return index


INITIAL = 'X_epiagent_initial'
BASELINE = 'X_epiagent_zero_shot'
INTEGRATED = 'X_epiagent_rdi'
TFIDF = 'X_epiagent_rdi_tfidf'


def compatible_initial(record, checkpoint_sha, options, config):
    return (record.get('checkpoint_sha256') == checkpoint_sha
            and all(record.get(k) == options.get(k, True) for k in ('seed', 'max_length', 'is_random'))
            and epiagent.encoder_settings(record['architecture']) == epiagent.encoder_settings(config))


def matching_input(data, bindings):
    from agent.tools.analysis.model_inputs import preprocessing_identity, matching_preprocessing_files
    record = data.uns['epiagent_matching']
    pins = preprocessing_identity(data.uns, record)
    if ('vocabulary_sha256' not in pins or not matching_preprocessing_files(pins, bindings)
            or not assembly_labels_match((data.uns.get('assembly'), 'hg38'))):
        raise ValueError('Matching inputs require the same vocabulary and preprocessing resources.')
    return record


def _publish_reference(original, root, provenance, classes, architecture, options, bindings):
    phase('saving_result')
    provenance.update(batch_label=options['batch_label'], batch_values=classes, architecture=architecture,
                      inference_batch_size=options.get('inference_batch_size', provenance['batch_size']),
                      is_random=options.get('is_random', True),
                      vocabulary_sha256=bindings['vocabulary']['sha256'],
                      frequency_sha256=bindings['frequency']['sha256'],
                      embedding_dim=original.obsm[INTEGRATED].shape[1])
    link = provenance
    if BASELINE in original.obsm and 'zero_shot_source' not in link:
        prior = original.uns.get('epiagent_rdi', {})
        link = dict(provenance, **{k:v for k,v in prior.items() if k.startswith('zero_shot_')})
        if 'zero_shot_source' in link or 'zero_shot_sha256' in link:
            link.setdefault('zero_shot_sampling', {k:prior[k] for k in ('seed','max_length','is_random') if k in prior})
    original.uns['epiagent_rdi'] = link
    original.write_h5ad(root/'reference.h5ad')


def _matching(path, original, slot, baseline):
    import h5py
    from anndata.io import read_elem
    with h5py.File(path, 'r') as handle:
        obs = handle['obs']
        if not np.array_equal(read_elem(obs[obs.attrs['_index']]), original.obs_names):
            raise ValueError('RDI matching and reference cell order differ')
        if slot and slot != 'X':
            original.obsm[slot] = read_elem(handle['X'])
        if baseline:
            key = INITIAL if INITIAL in handle['obsm'] else BASELINE
            original.obsm[BASELINE] = read_elem(handle['obsm'][key])
        if slot:
            return read_elem(obs['cell_sentences']).tolist()


def reference_embeddings(data, original, checkpoint, frequency, root, options, provenance,
                         bindings, saved, matching, include_source):
    batch, classes = options['batch_label'], saved['batches']
    label = options['label_column']
    if label is not None and label not in original.obs:
        raise ValueError('Missing selected reference label column')
    index = batch_index(original.obs[batch], classes)
    slot = 'X' if provenance['preparation'] == 'ordered_native_tfidf' else TFIDF
    installed = bindings['checkpoint']
    prior = original.uns.get('epiagent_rdi', {})
    sampling = ('seed', 'max_length', 'is_random')
    have_reference = INTEGRATED in original.obsm
    if have_reference:
        if (prior.get('model_sha256') != provenance['checkpoint_sha256']
                or prior.get('batch_label') != batch or list(prior.get('batch_values', ())) != classes
                or any(prior.get(k) != options[k] for k in sampling)
                or any(prior.get('architecture', {}).get(k, v) != v for k, v in saved['architecture'].items())):
            raise ValueError('Existing reference and selected model, batches or inference settings differ.')
        provenance.update(reused_reference_sha256=provenance['source_sha256'],
                          model_sha256=prior['model_sha256'], tfidf_slot=prior['tfidf_slot'],
                          tfidf_frequency_usage=prior['tfidf_frequency_usage'])
        provenance['batch_size'] = int(prior.get('inference_batch_size', options['batch_size']))
        for key in ('input_measurement', 'matching_sha256', 'sentence_field', 'model_source', 'model_config_sha256', 'device'):
            if key in prior:
                provenance[key] = prior[key]
    if options['zero_shot'] and BASELINE in original.obsm:
        if (prior.get('zero_shot_sha256', prior.get('zero_shot_source')) != installed['sha256']
                or any(prior.get('zero_shot_sampling', prior).get(k) != options[k] for k in sampling)):
            raise ValueError('Existing baseline has a different or unknown model or sampling identity.')
        provenance.update(zero_shot_source='retained', zero_shot_sha256=installed['sha256'])
        if 'zero_shot_sampling' in prior:
            provenance['zero_shot_sampling'] = prior['zero_shot_sampling']
    need_baseline = options['zero_shot'] and BASELINE not in original.obsm
    pin, initial = matching or (None, None)
    reuse = (pin and need_baseline
             and compatible_initial(initial, installed['sha256'], options, options.get('backbone_config'))
             and (not have_reference or prior.get('matching_sha256') == pin['sha256']))
    if not have_reference and slot != 'X' and slot in original.obsm:
        raise ValueError('Reference TF-IDF slot already exists.')
    if reuse or pin and not have_reference:
        include_source(pin['path'], pin['sha256'])
        sentences = _matching(pin['path'], original, None if have_reference else slot, reuse)
        provenance.update(tfidf_frequency_usage=saved['tfidf_frequency_usage'], matching_sha256=pin['sha256'])
        if reuse:
            provenance.update(zero_shot_source='matching', zero_shot_sha256=installed['sha256'])
            need_baseline = False
    elif not have_reference:
        prepared, sentences = prepare_sentences(data, frequency, provenance)
        if slot != 'X':
            original.obsm[slot] = prepared.X
    elif need_baseline:
        if field := prior.get('sentence_field'):
            sentences = original.obs[field].tolist()
        else:
            # Earlier references kept TF-IDF without the derived sentences.
            values = original.X if slot == 'X' else original.obsm[slot]
            prepared = ad.AnnData(values, obs=original.obs[[]])
            sentences = prepare_sentences(prepared, None, {'preparation':'ordered_native_tfidf'})[1]
    if not have_reference:
        provenance['tfidf_slot'] = slot
        field = 'cell_sentences'
        if slot != 'X' and field in original.obs:
            field = 'epiagent_rdi_sentences'
            if field in original.obs:
                raise ValueError('Reference sentence field already exists.')
        if field not in original.obs:
            original.obs[field] = sentences
        provenance['sentence_field'] = field
    if need_baseline:
        include_source(installed['path'], installed['sha256'])
        phase('loading_model')
        base = epiagent.load_model(installed['path'], options['device'], config=options.get('backbone_config'))
        inference = {k:options[k] for k in ('device','max_length','batch_size','is_random')}
        original.obsm[BASELINE] = epiagent.embed(base, sentences, phase='pretrained_embeddings', **inference)
        provenance.update(zero_shot_source=installed['sha256'], zero_shot_sha256=installed['sha256'])
        if have_reference:
            provenance['zero_shot_sampling'] = dict(inference, seed=options['seed'])
        del base
    architecture = prior.get('architecture', saved['architecture']) if have_reference else saved['architecture']
    if not have_reference:
        phase('loading_model')
        model = load_model(checkpoint, architecture, options['device'], from_backbone=False)
        if len(classes) != model.batch_embedding.num_embeddings:
            raise ValueError('Batch labels must cover the model batch embedding axis')
        ids = [index[v] for v in original.obs[batch]]
        original.obsm[INTEGRATED] = _infer(model, sentences, ids, options)
        architecture = model._agent_rdi_config
        provenance['model_sha256'] = provenance['checkpoint_sha256']
    provenance['label_column'] = label
    _publish_reference(original, root, provenance, classes, architecture, options, bindings)
    result = dict(provenance, batches=classes, model_path=str(checkpoint) if checkpoint else None,
                  resources={k:{'sha256':bindings[k]['sha256']} for k in ('vocabulary','frequency')})
    if pin and not have_reference:
        result['initial_encoder'] = {key:initial[key] for key in ('checkpoint_sha256', 'architecture', *sampling)}
    return result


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
    initial = epiagent.embed(model, sentences, **common)
    if initial.ndim != 2 or len(initial) != data.n_obs:
        raise ValueError('Unexpected initial embedding dimensions')
    tfidf.obsm[INITIAL] = initial
    from agent.tools.training_progress import phase, observe_trainer, observe_ot
    observe_trainer(model, root)
    phase('preparing_ot')
    budget = options.get('ot_max_iterations', 2_000_000)
    matched = generate_adata_for_RDI(tfidf, INITIAL, batch, budget, _observe=observe_ot, _batch_index=index)
    lineage = matched.obs[['source','original_cell_id','original_batch','matched_cell_id','batch_pair','matching_distance',batch]]
    lineage.to_csv(root/'matching.tsv', sep='\t', index_label='training_row')
    dataset = CellDatasetForRDI(matched, matched.obs['cell_sentences'], matched.obs['predicted_cell_sentences'],
        max_length=common['max_length'], alpha_for_CCA=1, is_random=True,
        num_cCRE=data.n_vars, batch_ids=[index[v] for v in matched.obs[batch]])
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True, collate_fn=collate_fn_for_RDI)
    batch_classifier = epiagent.auxiliary_classifier(auxiliary, initial.shape[1], len(classes))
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
        matching=dict(embedding=INITIAL, model_sha256=provenance['checkpoint_sha256'], cost='cosine', mass='uniform', method='ot.emd', numItermax=budget, selection='row_argmax',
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
        tfidf.obs = data.obs.assign(cell_sentences=sentences)
        tfidf.var_names = data.var_names
        tfidf.uns.update(species=record['species'], assembly=record['assembly'], matrix_semantics='native_tfidf',
                         vocabulary_sha256=bindings['vocabulary']['sha256'],
                         epiagent_matching={k:record[k] for k in ('source_sha256', 'checkpoint_sha256', 'architecture',
                             'seed', 'max_length', 'is_random', 'tfidf_frequency_usage', 'resources', 'batch_label')})
        if provenance['preparation'] == 'ordered_native_tfidf':
            # X is already stored on the exact linked source.
            tfidf.X = None
        tfidf.write_h5ad(root/'matching.h5ad')
        return record
    slot = 'X' if provenance['preparation'] == 'ordered_native_tfidf' else TFIDF
    initial_key = BASELINE if 'checkpoint' in bindings else INITIAL
    if {initial_key, INTEGRATED, slot} & original.obsm.keys() or 'epiagent_rdi' in original.uns:
        raise ValueError('Input already contains RDI output representations or provenance')
    original.obsm[initial_key] = initial
    original.obsm[INTEGRATED] = _infer(model, sentences, [index[v] for v in data.obs[batch]], options)
    if slot != 'X':
        original.obsm[slot] = tfidf.X
    link = dict(provenance, label_column=label, model_sha256=record['files']['model.pth'], model_manifest='training.json',
                model_manifest_sha256=manifest_sha, tfidf_slot=slot, initial_embedding=initial_key)
    if initial_key == BASELINE:
        link.update(zero_shot_source='matching', zero_shot_sha256=record['checkpoint_sha256'])
    _publish_reference(original, root, link, classes, model._agent_rdi_config, options, bindings)
    return record
