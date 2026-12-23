"""Bind a measured human perturbation panel to native EpiAgent training and inference."""
import gzip
from hashlib import sha256
from io import BytesIO
import json
import tempfile
from contextlib import nullcontext
from importlib import metadata

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch
from .weights import state_dict, human_config
from torch.utils.data import DataLoader

from agent.tools.analysis.cell_representation import selected_genes
from agent.tools.analysis.perturbation_panel import context_labels, experimental_metadata, identities, supervision, vocabulary
from agent.tools.analysis.model_inputs import pt_decoder_mode, write_training
from agent.tools.training_progress import observe_trainer, phase, observe_batch_writes
from . import epiagent
from .cell_prediction import imputation_features
from .epiagent_osp import _signals


def observed_graph(observed, resources, vocab):
    with gzip.open(resources['go'], 'rt') as stream:
        mapping = json.load(stream)
    names, ids = {}, {}
    resolved, _ = identities(observed, vocab)
    for label, identifier in resolved.items():
        name = vocab.names[identifier]
        if name not in mapping or not mapping[name]:
            raise ValueError(f'No GO term set for approved gene {name}')
        names[label] = name
        ids[name] = identifier
    genes = sorted(ids)
    from epiagent.utils import perturbation_go_graph
    edges, weights = perturbation_go_graph([set(mapping[name]) for name in genes])
    return names, dict(genes=genes, hgnc=ids, edge_index=edges, edge_weight=weights,
                       threshold=.1, k=20, gnn_layers=1)


def load_model(checkpoint, graph, width, device, *, from_backbone, config=None):
    from epiagent.model import EpiAgent_PT
    state = state_dict(checkpoint)
    options = human_config(state, config)
    if from_backbone:
        options['pos_weight_for_CCA'] = torch.tensor(1.)
    else:
        from .weights import layer_count
        options['num_layers_GNN'] = (config or {}).get('num_layers_GNN', layer_count(state, 'sim_layers.'))
    edges = torch.as_tensor(graph['edge_index'], dtype=torch.long) if 'edge_index' in graph else state['edge_index']
    weights = torch.as_tensor(graph['edge_weight'], dtype=torch.float32) if 'edge_weight' in graph else state['edge_weight']
    with torch.device('meta'):
        model = EpiAgent_PT(**options, gene_count=len(graph['genes']), decoder_features=width,
                            edge_index=edges, edge_weight=weights)
    if from_backbone:
        if 'perturbation_embedding.weight' in state:
            raise ValueError('Select a backbone without an existing perturbation panel.')
        state.pop('criterion_SR.pos_weight', None)
        for layer in ('signal_decoder','perturbation_embedding','sim_layers','layer_norm_for_GCN'):
            module = getattr(model, layer).to_empty(device='cpu')
            if isinstance(module, torch.nn.ModuleList):
                for submodule in module:
                    submodule.reset_parameters()
            else:
                module.reset_parameters()
            state.update({layer+'.'+key: value for key,value in module.state_dict().items()})
        state.update(edge_index=edges, edge_weight=weights)
        state['criterion_CCA.pos_weight'] = options['pos_weight_for_CCA']
    elif (edges is not state['edge_index'] and not torch.equal(state['edge_index'], edges)
          or weights is not state['edge_weight'] and not torch.equal(state['edge_weight'], weights)):
        raise ValueError('Checkpoint topology differs from the accepted panel graph')
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def training_population(data, options, resources):
    """Build the graph from the entire reference before selecting supervised rows."""
    column, control = options['condition_column'], options['control_label']
    labels = data.obs[column]
    if (not data.obs_names.is_unique or not all(isinstance(v,str) and v.strip() for v in labels)
            or control not in set(labels)):
        raise ValueError('Training requires unique cell IDs, complete perturbation labels and measured controls')
    observed = sorted(set(labels) - {control})
    if not observed:
        raise ValueError('Supply measured perturbations in the Reference')
    vocab = vocabulary(resources['hgnc'])
    names, graph = observed_graph(observed, resources, vocab)
    supervised = supervision(set(graph['genes']), vocab, positive=options['training_genes'])
    context = options['context_column']
    eligible = labels.map(names).isin(supervised)
    if context:
        strata = data.obs[context]
        if strata[eligible].isna().any():
            raise ValueError('Supervised cells lack selected matching contexts')
        eligible |= labels.eq(control) & strata.isin(strata[eligible])
    else:
        eligible |= labels.eq(control)
    return names, graph, supervised, eligible


def _axes(graph, axis):
    return graph['genes'], sha256(np.asarray(axis, dtype='<i8').tobytes()).hexdigest()


def _canonical_axis(tfidf, axis):
    # Valid decoder indices are unique and in bounds. A permutation still needs its order.
    return len(axis) == tfidf.n_vars and pd.Index(axis).is_monotonic_increasing


def saved_axes(root, training, files):
    """Inspect only the pinned decoder table, from the same bytes used for verification."""
    path = root / 'decoder.tsv.gz'
    pin = next(row for row in files if row['path'] == str(path))
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin['sha256']:
        raise ValueError('Checkpoint decoder feature table changed')
    axis = pd.read_csv(BytesIO(raw), compression='gzip', sep='\t', usecols=['canonical_index'])
    return _axes(training['graph'], axis.canonical_index)


def decoder_axis(tfidf, checkpoint, options, saved):
    names = saved.get('decoder_ccres')
    canonical = None
    if options.get('decoder_path') or not options.get('weights_path'):
        path = options.get('decoder_path') or checkpoint.parent/'decoder.tsv.gz'
        from agent.tools.analysis.model_inputs import compressed_table
        table = compressed_table(path, sep='\t', dtype={'ccre':str})
        if names and not np.array_equal(table.ccre, names):
            raise ValueError('Supplied decoder differs from the recorded cCRE order.')
        names, canonical = table.ccre, table.get('canonical_index')
    full = pt_decoder_mode(options, saved) == 'all'
    requested = options.get('features')
    if requested:
        axis = imputation_features(tfidf, 'explicit', None, requested)
        if names is not None and not np.array_equal(names, tfidf.var_names[axis]):
            raise ValueError('Requested decoder order differs from the starting PT model.')
    elif names is not None:
        names = pd.Index(names)
        if not names.is_unique:
            raise ValueError('Select distinct cCRE identities')
        axis = tfidf.var_names.get_indexer(names)
    elif full:
        axis = np.arange(len(tfidf.var_names))
    else:
        raise ValueError('Supply the ordered decoder features.')
    if full and len(axis) != len(tfidf.var_names):
        raise ValueError('The declared full decoder must include every cCRE.')
    if ((axis < 0).any() or len(axis) != saved.get('decoder_features', len(axis))
            or canonical is not None and not np.array_equal(axis, canonical)):
        raise ValueError('Frozen decoder feature identities differ from preprocessing')
    if saved.get('decoder_axis_sha256') and _axes(saved['graph'], axis)[1] != saved['decoder_axis_sha256']:
        raise ValueError('Frozen decoder feature order differs from the model.')
    return axis


def train(data, checkpoint, frequency, root, options, provenance, bindings, resources, *, prior=None, sources=()):
    from .epiagent_stages import TrainingInputs
    from epiagent.dataset import TrainCellDatasetForPT, collate_fn_for_PT_train
    from epiagent.train import fine_tune_epiagent_for_UFE
    from epiagent.utils import match_control_cells
    column, control = options['condition_column'], options['control_label']
    names, graph, supervised, eligible = training_population(data, options, resources)
    counts = data.obs[column].value_counts().reindex(list(names), fill_value=0).to_dict()
    held_out = sorted(set(graph['genes']) - set(supervised))
    initial = options.get('initial_model', {})
    panel = initial.get('graph')
    if panel:
        if panel['genes'] != graph['genes'] or 'hgnc' in panel and panel['hgnc'] != graph.get('hgnc'):
            raise ValueError('Starting PT perturbation identities differ from the measured panel.')
        if (set(initial.get('supervised', supervised)) != set(supervised)
                or set(initial.get('held_out', held_out)) != set(held_out)):
            raise ValueError('Starting PT supervision or held-out identities differ.')
    context = options['context_column']
    reference_metadata = experimental_metadata(data.obs, context)
    observed_modalities = reference_metadata.get('perturbation_type', [])
    data = data[eligible]
    device = options['device']
    stages = TrainingInputs(root, prior, provenance, sources)

    axis = None

    def build(tfidf, restored):
        nonlocal axis
        if panel:
            axis = decoder_axis(tfidf, checkpoint, options, initial)
        else:
            axis = imputation_features(tfidf, options['feature_mode'], options['top_n'], options['features'])
        pd.DataFrame(dict(canonical_index=axis, ccre=tfidf.var_names[axis])).to_csv(
            root/'decoder.tsv.gz', sep='\t', index=False)
        return load_model(restored or checkpoint, graph, len(axis), device,
                          from_backbone=not (panel or restored), config=options.get('backbone_config'))

    model, tfidf, sentences, zero = stages.prepare(data, frequency, options, bindings, 'EpiAgent_PT',
        build, graph=graph)
    observe_trainer(model, root)
    labels = data.obs[column]
    contexts = data.obs[context].to_numpy() if context else np.full(data.n_obs, 'all')
    cell_ids = data.obs_names.to_numpy()
    examples = [(i,i,-1) for i in range(data.n_obs)]
    budget = options.get('ot_max_iterations', 2_000_000)
    saved = stages.matching(budget, condition_column=column, source=control, targets=supervised,
                            context_column=context, observed_labels=names)
    if saved is None:
        evidence = []
        groups = []
        targets = labels.map(names)
        for group in pd.unique(contexts):
            controls = np.flatnonzero((contexts == group) & labels.eq(control))
            if not len(controls):
                raise ValueError(f'No measured controls for matching context {group}')
            for gene in supervised:
                measured = np.flatnonzero((contexts == group) & targets.eq(gene))
                if len(measured):
                    groups.append((group, gene, controls, measured))
        for group, gene, controls, measured in groups:
            matched, distance, mass = match_control_cells(zero, controls, measured, budget,
                group=[str(group), gene], total=len(groups), observe=stages.observe)
            evidence.extend(zip(cell_ids[controls], cell_ids[matched], [gene]*len(matched),
                                [group]*len(matched), distance, mass))
        saved = pd.DataFrame(evidence, columns=['source_cell','target_cell','target_gene','context',
                                               'cosine_distance','transport_mass'])
        stages.publish_matches(saved, index=False)
    left = data.obs_names.get_indexer(saved.source_cell)
    right = data.obs_names.get_indexer(saved.target_cell)
    if min(left.min(), right.min()) < 0:
        raise ValueError('Stored PT pairs differ from the eligible population')
    gene_ids = {gene: i for i, gene in enumerate(graph['genes'])}
    examples.extend((int(s), int(t), gene_ids[gene]) for s,t,gene in zip(left, right, saved.target_gene))
    dataset = TrainCellDatasetForPT(tfidf.X, sentences, examples, axis, max_length=options['max_length'], is_random=True)
    loader = DataLoader(dataset, batch_size=options['batch_size'], shuffle=True, collate_fn=collate_fn_for_PT_train)
    native_options = dict(num_steps=options['steps'], learning_rate=options['learning_rate'],
        warmup_steps=options['warmup_steps'], log_steps=options['log_steps'], is_logging=False,
        optimizer_fused=torch.device(device).type=='cuda')
    if options.get('scheduler') is not None:
        native_options['scheduler'] = options['scheduler']
    from .training_checkpoint import attach
    if options.get('save_steps') is not None:
        native_options['save_steps'] = options['save_steps']
    verified = panel and initial.get('decoder_axis_sha256')
    axes = (graph['genes'], verified) if verified else _axes(graph, axis)
    attach(model, options, graph=graph, supervised=supervised, pairs=examples,
           axes=axes)
    fine_tune_epiagent_for_UFE(model, loader, device=device, save_dir=str(root), **native_options)
    phase('saving_checkpoint')
    if not hasattr(model, '_agent_resume'):
        torch.save(model.state_dict(), root/'model.pth')
    support = dict.fromkeys(graph['genes'], 0)
    for source, target in zip(*graph['edge_index']):
        if source != target and graph['genes'][source] in supervised:
            support[graph['genes'][target]] += 1
    modality = options['modality']
    if modality is None and len(observed_modalities) == 1:
        modality = observed_modalities[0]
    mode = options['feature_mode']
    if panel:
        # The selected decoder fixes the order, regardless of fresh-training defaults.
        mode = 'all' if _canonical_axis(tfidf, axis) else 'explicit'
    record = dict(provenance, task='train_pt_model', model_class='EpiAgent_PT', architecture=epiagent.architecture(model),
        graph=graph, supervised=supervised, held_out=held_out, supervised_neighbors=support,
        observed_labels=names, observed_label_counts=counts, reference_metadata=reference_metadata,
        analysis_scope='grouped' if context else 'pooled', condition_column=column,
        control_label=control, context_column=context,
        training_contexts=list(map(str,pd.unique(contexts))) if context else [], modality=modality,
        declared_modality=options['modality'], observed_modalities=observed_modalities,
        training_cells=data.n_obs, training_rows=len(examples), conditioned_rows=len(saved),
        matching=stages.identity,
        resources=bindings, feature_mode=mode,
        decoder_features=len(axis), decoder_axis_sha256=axes[1], initialization='restored' if panel or provenance.get('checkpoint_parent') else 'torch.nn.Linear.reset_parameters',
        training_config=dict(native_options, **model._agent_training_config),
        objective='unit-weight CCA + continuous TF-IDF MSE', requested_iterations=options['steps'],
        versions={pkg:metadata.version(pkg) for pkg in ['torch','torch-geometric','epiagent','POT','anndata']},
        **model.training_observations)
    write_training(root, record)
    return record


def summarize_query(totals, measured, axis, requested, graph, codes, groups, context, root):
    """Turn the per-context decoder sums into means and reuse the same storage for plots."""
    from .scientific_figures import panels, save
    from .response_summary import describe_change, extremes, overview
    scope = f'grouped by {context}' if context else 'pooled'
    limits = [[np.inf, -np.inf] for _ in range(2)]
    series, largest, summaries = [], [], []
    axis = np.asarray(axis)
    if measured is not None and measured.shape != (len(codes), len(axis)):
        raise ValueError('Prediction and measured control axes differ')
    table = gzip.open(root/'changes.tsv.gz', 'wt', compresslevel=4) if measured is not None else nullcontext()
    with table as stream:
        for k, group in enumerate(groups):
            rows = np.flatnonzero(codes == k)
            if measured is not None:
                controls = measured if len(groups) == 1 else measured[rows]
                baseline = np.asarray(controls.mean(axis=0, dtype=np.float64)).ravel()
            for i, gene in enumerate(requested):
                values = totals[k, i]
                mean = values[0]
                mean /= len(rows)
                if measured is not None:
                    largest.extend(extremes(axis, mean, baseline, gene, group, len(rows)))
                    np.subtract(mean, baseline, out=values[1])
                    summaries.append(describe_change(gene, group, len(rows), values[1]))
                    changes = pd.DataFrame(dict(target_gene=gene, target_hgnc_id=graph['hgnc'][gene],
                        context_column=context, context=group, query_controls=len(rows), ccre=axis,
                        predicted_mean=mean, measured_control_mean=baseline, predicted_change=values[1]))
                    changes.to_csv(stream, sep='\t', index=False, header=not series)
                    del changes
                series.append((gene if not context else f'{gene} ({group})', values))
                for limit, vector in zip(limits, values):
                    limit[:] = min(limit[0], vector.min()), max(limit[1], vector.max())
    for index, (title, output) in enumerate([
            ('Predicted mean accessibility', 'pt-signal.png'),
            ('Predicted change from measured Query controls', 'pt-change.png')]):
        if index and measured is None:
            return
        edges = np.histogram_bin_edges(limits[index], bins=60)
        fig, (ax,) = panels()
        for label, values in series:
            ax.stairs(np.histogram(values[index], bins=edges)[0], edges, label=label)
        ax.set(title=f'{title}\nMeasured Query controls · {scope}', xlabel='Native TF-IDF', ylabel='cCREs',
               xlim=(edges[0], edges[-1]))
        ax.legend(loc='center left', bbox_to_anchor=(1, .5), fontsize=8)
        save(fig, root, output)
    overview(root, axis, largest, [(name, values[1]) for name, values in series[:24]], summaries,
             title=f'Predicted changes from controls · {len(requested)} perturbations · {len(codes)} input cells')


def predict(data, checkpoint, frequency, root, options, provenance, bindings, saved, hgnc_path):
    from epiagent.dataset import CellDataset, collate_fn
    from anndata.io import write_elem
    original = selected_genes(options['target_genes'])
    vocab = vocabulary(hgnc_path)
    resolved, _ = identities(original, vocab)
    graph = saved['graph']
    panel, _ = identities(graph['genes'], vocab)
    if panel != graph.get('hgnc', panel) or len(set(panel.values())) != len(graph['genes']):
        raise ValueError('The gene panel contains ambiguous perturbation identities')
    if 'supervised' in saved and 'held_out' in saved:
        supervised, held = set(saved['supervised']), set(saved['held_out'])
        if supervised & held or supervised | held != set(graph['genes']):
            raise ValueError('PT supervision and held-out genes must partition the model panel.')
    graph = dict(graph, hgnc=panel)
    nodes = {identity:gene for gene,identity in panel.items()}
    target_ids = list(dict.fromkeys(resolved.values()))
    if not set(target_ids).issubset(nodes):
        raise ValueError('Select target genes from the accepted model panel')
    requested = [nodes[key] for key in target_ids]
    condition = options['condition_column']
    if condition or options['control_label'] or options['query_population'] == 'by_condition':
        condition = condition or saved.get('condition_column')
        mask = data.obs[condition].eq(options['control_label'] or saved.get('control_label'))
        data = data[mask]
    elif options['query_population'] != 'control_only':
        raise ValueError('Declare control_only or identify the Query control population')
    elif saved.get('condition_column') in data.obs and not data.obs[saved.get('condition_column')].eq(saved.get('control_label')).all():
        raise ValueError('Control-only declaration conflicts with recorded Query conditions')
    if not data.n_obs or not data.obs_names.is_unique:
        raise ValueError('PT requires selected control cells with unique identities')
    tfidf, sentences = _signals(data, frequency, options, provenance, bindings)
    from .response_summary import verify_scale
    comparable = verify_scale(data, provenance, saved, bindings)
    axis = decoder_axis(tfidf, checkpoint, options, saved)
    device = options['device']
    model = load_model(checkpoint, graph, len(axis), device, from_backbone=False, config=saved.get('architecture')).eval()
    common = dict(device=device, batch_size=options['batch_size'], max_length=options['max_length'], is_random=True)
    resting = epiagent.embed(model, sentences, phase='resting_embeddings', **common).astype('f4', copy=False)
    obs = pd.concat([data.obs] * len(requested))
    obs['query_cell_id'] = obs.index
    obs['target_gene'] = np.repeat(np.asarray(requested, dtype=object), data.n_obs)
    obs['target_hgnc_id'] = obs['target_gene'].map(graph['hgnc'])
    if 'supervised' in saved and 'held_out' in saved:
        obs['training_role'] = np.where(obs['target_gene'].isin(saved['supervised']), 'supervised', 'held_out')
    obs.index = [f'{gene}:{cell}' for gene in requested for cell in data.obs_names]
    path = root/'predicted.h5ad'
    output = ad.AnnData(obs=obs, var=tfidf.var.iloc[axis].copy())
    output.uns.update(matrix_semantics='pt_predicted_tfidf', assembly='hg38',
                      frequency_sha256=bindings['frequency']['sha256'], vocabulary_sha256=bindings['vocabulary']['sha256'])
    output.write_h5ad(path)
    source = CellDataset(sentences, max_length=options['max_length'], is_random=True)
    loader = DataLoader(source, batch_size=options['batch_size'], collate_fn=collate_fn)
    context = options['context_column']
    strata = context_labels(data.obs, context) if context else np.full(data.n_obs, 'pooled')
    codes, groups = pd.factorize(strata)
    device_type = torch.device(device).type
    with (torch.inference_mode(), torch.autocast(device_type=device_type, enabled=device_type=='cuda'),
          h5py.File(path,'r+') as h, tempfile.TemporaryFile(dir=root) as scratch):
        # File-backed sums and optional changes keep wide panels out of the Python heap.
        totals = np.memmap(scratch, mode='w+', dtype=np.float64,
                           shape=(len(groups), len(requested), 2 if comparable else 1, len(axis)))
        genes = model.gene_representations()
        X = h.create_dataset('X', shape=(len(obs),len(axis)), dtype='f4', chunks=True)
        shape = (len(obs), resting.shape[1])
        conditioned = h.create_dataset('obsm/X_epiagent_pt', shape, dtype='f4')
        controls = h.create_dataset('obsm/X_epiagent_control', shape, dtype='f4')
        for dataset in (X, conditioned, controls):
            dataset.attrs.update({'encoding-type':'array','encoding-version':'0.2.0'})
        start = 0
        gene_indices = {gene:i for i, gene in enumerate(graph['genes'])}
        batches = ((gene_indices[gene], batch) for gene in requested for batch in loader)
        for gene_idx, batch in observe_batch_writes(batches, total=len(obs), cell_count=lambda item: len(item[1]),
                                                phase='conditional_response'):
            stop = start + len(batch)
            if start % data.n_obs == 0:
                controls[start:start + data.n_obs] = resting
            result = model(batch.to(device), cls_condition_cached=genes[gene_idx].expand(len(batch),-1),
                           return_SD_output=True)
            signal = result['predicted_signals'].float().cpu().numpy()
            if signal.shape != (len(batch), len(axis)) or not np.isfinite(signal).all():
                raise ValueError('Invalid PT decoder dimensions or nonfinite predictions')
            X[start:stop] = signal
            for offset, row in enumerate(signal, start):
                target, cell = divmod(offset, data.n_obs)
                totals[codes[cell], target, 0] += row
            conditioned[start:stop] = result['transformer_outputs'][:,0].float().cpu().numpy()
            start = stop
        phase('prediction_summary')
        measured = tfidf.X if comparable else None
        if comparable and not _canonical_axis(tfidf, axis):
            measured = measured[:, axis]
        summarize_query(totals, measured, output.var_names, requested, graph, codes, groups, context, root)
        query_contexts = sorted(set(map(str, groups))) if context else []
        known_contexts = set(saved.get('training_contexts', [])) if context and context == saved.get('context_column') else set()
        provenance.update(condition_column=condition or saved.get('condition_column'),
            control_label=options['control_label'] or saved.get('control_label'), context_column=context, analysis_scope='grouped' if context else 'pooled',
            query_metadata=experimental_metadata(data.obs, context), requested_labels=original, target_hgnc_ids=target_ids,
            observed_query_modalities=sorted(set(data.obs['perturbation_type'].dropna().astype(str))) if 'perturbation_type' in data.obs else [],
            seen_query_contexts=sorted(set(query_contexts) & known_contexts),
            unseen_query_contexts=sorted(set(query_contexts) - known_contexts) if known_contexts else [], target_genes=requested, supervised=saved.get('supervised', []),held_out=saved.get('held_out', []),
            predicted_cells=len(obs), query_controls=data.n_obs, decoder_features=len(axis), modality=saved.get('modality'),
            observed_training_modalities=saved.get('observed_modalities', []),
            query_contexts=query_contexts, training_contexts=saved.get('training_contexts', []), state_projection='Not requested',
            measurement='pt_predicted_tfidf',trained_model_sha256=options['trained_model_sha256'])
        write_elem(h['uns'],'pt_prediction',{k:v for k,v in provenance.items() if v is not None})
    return len(obs)
