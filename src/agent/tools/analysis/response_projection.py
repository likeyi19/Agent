"""One joint fit over compatible EpiAgent CLS vectors, independent of evaluation."""
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd

from agent.tools._file_identity import checked_file, pins as file_pins, snapshots, unchanged
from agent.tools.data.authority_context import current
from .sequence_prediction import library, write


def state_projection(x, seed):
    import umap
    if len(x) < 3 or not np.any(x != x[0]):
        raise ValueError('Joint UMAP needs at least three rows and two distinct embeddings')
    neighbors = min(15, len(x) - 1)
    projection = umap.UMAP(n_neighbors=neighbors, init='random', random_state=seed, n_jobs=1)
    return projection.fit_transform(x), neighbors


def populations(prediction, observed=None):
    from agent.tools.models.response_summary import response_rows
    pt, info, ids, genes = response_rows(prediction)
    source = info.get('source_sha256', 'prediction')
    controls = np.asarray(prediction.obsm['X_epiagent_control' if pt else 'X_epiagent_resting'])
    predicted = np.asarray(prediction.obsm['X_epiagent_pt' if pt else 'X_epiagent_osp'])
    unique = ids
    if pt:
        codes, unique = pd.factorize(ids, sort=False)
        first = np.flatnonzero(~pd.Index(ids).duplicated())
        shared = controls[first]
        for start in range(0, len(ids), len(first)):
            block = slice(start, start + len(first))
            if not np.array_equal(controls[block], shared[codes[block]]):
                raise ValueError('Inconsistent shared controls')
        controls = shared
    groups = [('Input', unique, info.get('control_label' if pt else 'query_resting_label', 'Control'),
               controls, source), ('Prediction', ids, genes, predicted, source)]
    if observed is not None:
        groups.append(('Measured', *observed))
    frames, vectors = [], []
    for state, cells, labels, values, identity in groups:
        if (values.shape != (len(cells), predicted.shape[1]) or not np.isfinite(values).all()
                or not len(cells) or state == 'Measured' and not pd.Index(cells).is_unique):
            raise ValueError('Invalid population embeddings or cell identities')
        frames.append(pd.DataFrame(dict(state=state, condition=labels, source_cell=cells, dataset=identity)))
        vectors.append(values)
    frame = pd.concat(frames, ignore_index=True)
    frame.index = pd.Index([f'row-{n}' for n in range(len(frame))])
    return frame, vectors


def measured(pred, path, checksum, args, parent, pins, pt):
    import h5py
    from .prediction_evaluation import _prepare_native_reference, _signals
    from .perturbation_panel import identities, vocabulary, hgnc_resource
    from agent.tools.models import epiagent, epiagent_osp, epiagent_pt
    from agent.tools.models.epiagent_rdi import prepare_sentences
    from agent.tools.data.model_ccre_matrix import _vocabulary
    from .model_inputs import prediction_encoder
    info = parent['provenance']
    with h5py.File(path) as handle:
        reference = _signals(handle)
        original = checksum == info['source_sha256']
        if original and not pt and 'observed_stimulated_embeddings' in pred.uns:
            field = args.get('reference_label') or info.get('condition_column')
            label = args.get('stimulated_label') or info['query_stimulated_label']
            labels = reference.obs[field]
            ids = reference.obs_names[labels.eq(label).fillna(False)]
            layout = pred.uns['osp_state_projection']
            stored = np.asarray(layout['cell_ids'])[np.asarray(layout['states']) == 'Observed stimulated']
            if len(ids) and np.array_equal(stored, ids):
                return ids, label, pred.uns['observed_stimulated_embeddings'], checksum
        options = dict(args)
        if original:
            options.setdefault('reference_assembly', info['assembly'])
            options.setdefault('reference_matrix_semantics', info.get('input_measurement'))
        catalog = library()
        data, _, extra = _prepare_native_reference(pred, reference, options, checksum, catalog, pt=pt)
        pins.update(extra)
        if pt and not extra:
            vocab = catalog.get(info['model_resource'])['resource']['files']['vocabulary']
            checked_file(vocab['path'], info['vocabulary_sha256'])
            pins[vocab['path']] = info['vocabulary_sha256']
            if not data.var_names.equals(_vocabulary(vocab['path'])[1]):
                raise ValueError('Measured states require the full ordered native cCRE axis')
        if (not pt and not data.var_names.equals(pred.var_names)
                or data.uns.get('preprocessing', 'epiagent.preprocessing.global_TFIDF') != 'epiagent.preprocessing.global_TFIDF'
                or not data.obs_names.is_unique or any(data.uns.get(k) != info[k]
                for k in ('frequency_sha256','vocabulary_sha256'))):
            raise ValueError('Measured states require the full ordered native cCRE axis and matching preprocessing')
        field = args.get('reference_label') or (original and info.get('condition_column'))
        if not field or field not in data.obs:
            raise ValueError('Select the measured outcome condition field')
        labels = data.obs[field]
        if pt:
            resource = hgnc_resource(catalog, expected=info['hgnc_sha256'])
            pins[resource['path']] = resource['sha256']
            names, _ = identities(labels.dropna(), vocabulary(resource['path']), allow_unmatched=True)
            targets = dict(zip(pred.obs.target_hgnc_id, pred.obs.target_gene))
            labels = labels.astype(object).map(names).map(targets)
        else:
            label = args.get('stimulated_label') or (original and info['query_stimulated_label'])
            if not label:
                raise ValueError('Select the measured stimulated condition')
            labels = labels.where(labels == label)
        rows = np.flatnonzero(labels.notna())
        if not len(rows):
            raise ValueError('No matching measured outcomes')
        obs = data.obs.iloc[rows]
        selected = ad.AnnData(data.X[rows, :], obs=obs[['cell_sentences']] if 'cell_sentences' in obs else obs[[]])
    _, sentences = prepare_sentences(selected, None, dict(preparation='ordered_native_tfidf'))
    checkpoint, training = prediction_encoder(parent,pins,pt=pt)
    device = info['device']
    model = (epiagent_pt.load_model(Path(checkpoint), training['graph'], training['decoder_features'],
                                    device, from_backbone=False, config=training.get('architecture')) if pt else
             epiagent_osp.load_model(checkpoint, training['architecture'], device, from_backbone=False))
    np.random.seed(int(info['seed']))
    vectors = epiagent.embed(model, sentences, device=device, batch_size=info['batch_size'],
        max_length=info['max_length'], is_random=True, phase='stimulated_embeddings')
    return selected.obs_names, labels.iloc[rows].to_numpy(), vectors.astype('f4', copy=False), checksum


# The drawing and delivery paths share the same field-to-artifact declaration.
COLORINGS = {'state.png': 'state', 'condition.png': 'condition'}


def draw(frame, xy, root, seed):
    from agent.tools.models.scientific_figures import panels, save, umap_point_size
    from matplotlib import colormaps
    from matplotlib.lines import Line2D
    if xy.shape != (len(frame), 2) or not np.isfinite(xy).all():
        raise ValueError('Missing or invalid joint coordinates')
    order = np.random.default_rng(seed).permutation(len(frame))
    for filename, field in COLORINGS.items():
        fig, (ax,) = panels()
        codes, labels = pd.factorize(frame[field])
        palette = colormaps['turbo'](np.linspace(.05,.95,len(labels)))
        ax.scatter(*xy[order].T, c=palette[codes[order]], s=umap_point_size(len(frame)), linewidths=0, alpha=.8)
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', title=f'Joint UMAP by {field} · {len(frame):,} cells and predictions')
        ax.legend([Line2D([], [], marker='o', linestyle='', color=c) for c in palette],
                  list(labels), loc='center left', bbox_to_anchor=(1,.5), fontsize=8, ncols=1+len(labels)//20)
        save(fig, root, filename)


def measured_reference(args):
    reference = args.get('reference_path')
    if args.get('include_measured') is not None and args['include_measured'] != bool(reference):
        from agent.orchestration.scientific_inputs import ScientificDiagnostic
        raise ScientificDiagnostic('EXPLICIT_INPUT_CONFLICT', 'The measured state selection and reference must agree')
    return reference


def read_embeddings(handle, pred, pt):
    from anndata.io import read_elem
    from .peak_h5ad import inspect
    slots = ('pt', 'control') if pt else ('osp', 'resting')
    keys = ['obsm/X_epiagent_' + name for name in slots]
    inspect(handle, require_matrix=False, metadata_paths=keys, storage_only=True)
    for key in keys:
        pred.obsm[key.split('/')[1]] = read_elem(handle[key])


def project(frame, vectors, root, seed, info, checksum, *, evaluation=False):
    from importlib.metadata import version
    vectors = np.vstack(vectors)
    xy, neighbors = state_projection(vectors, seed)
    metadata = dict(seed=seed, state_counts=frame.state.value_counts().to_dict(),
        plotted_rows=len(frame), missing_coordinates=0, n_neighbors=neighbors, method='Joint UMAP', umap_version=version('umap-learn'),
        prediction_sha256=checksum, init='random',
        repeated_coordinates=len(frame)-len(np.unique(xy,axis=0)), draw_order='seeded permutation')
    if info.get('checkpoint_sha256'):
        metadata['checkpoint_sha256'] = info['checkpoint_sha256']
    from .figure_fonts import optional_plot
    slots = {'X_umap':xy}
    if not evaluation:
        slots['X_epiagent'] = vectors
    ad.AnnData(obs=frame, obsm=slots, uns={'projection':metadata}).write_h5ad(root/'states.h5ad')
    with optional_plot(root):
        draw(frame, xy, root, seed)
    return metadata


def evaluation_layout(handle, prediction, pt, checksum, args, root):
    import h5py
    from anndata.io import read_elem
    from .categorical import layout_values, selected_observations
    from .peak_h5ad import inspect
    if path := args.get('coordinates_path'):
        with h5py.File(path) as source:
            key = 'uns/projection/prediction_sha256'
            inspect(source, require_matrix=False, metadata_paths=(key,))
            if read_elem(source[key]) != checksum:
                raise ValueError('Response coordinates belong to a different prediction.')
            frame = selected_observations(source, ('condition', 'state'))
            xy = layout_values(source, 'X_umap', len(frame))
            draw(frame, xy, root, args.get('umap_seed', 0))
    elif 'obsm/X_epiagent_' + ('pt' if pt else 'osp') in handle:
        read_embeddings(handle, prediction, pt)
        info = prediction.uns.get('pt_prediction' if pt else 'osp_prediction', {})
        project(*populations(prediction), root, args.get('umap_seed', 0), info, checksum, evaluation=True)


def execute(args, identity):
    from . import cell_representation as rep
    start = time.monotonic()
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Select an empty projection directory')
    path = Path(args['input_path'])
    reference = measured_reference(args)
    source = path.with_name('manifest.json')
    before = snapshots([path, *([reference, source] if reference else [])])
    sources = file_pins(before)
    pins = {item['path']:item['sha256'] for item in sources}
    import h5py
    from .prediction_evaluation import _signals
    with h5py.File(path) as handle:
        pred = _signals(handle)
        pt = pred.uns.get('matrix_semantics') == 'pt_predicted_tfidf'
        info = pred.uns.get('pt_prediction' if pt else 'osp_prediction', {})
        read_embeddings(handle, pred, pt)
        observed = None
        if reference:
            publication = rep.OWNERS[rep.PT_PREDICT if pt else rep.OSP_PREDICT].publication
            manifest, pin = publication.load(source, pins[str(source)])
            accepted = publication.result(manifest, source, pin)
            if accepted['analysis_path'] != str(path) or accepted['analysis_sha256'] != pins[str(path)]:
                raise ValueError('Select the exact published prediction')
            info = manifest['provenance']
            observed = measured(pred, reference, pins[str(reference)], args, manifest, pins, pt)
        seed = int(args.get('seed', 0))
        frame, vectors = populations(pred, observed)
    del pred
    metadata = project(frame, vectors, root, seed, info, pins[str(path)])
    owner = rep.OWNERS[rep.PROJECT]
    sources = sorted([*sources, *file_pins(set(pins) - before.keys())], key=lambda row: row['path'])
    if any(pins[row['path']] != row['sha256'] for row in sources):
        raise ValueError('Projection source changed')
    unchanged(before)
    result = dict(status='success', method='epiagent', species='human', n_cells=len(frame),
                  runtime_seconds=time.monotonic()-start)
    record = dict(arguments=args, contract=owner.CONTRACT, profile=owner.publication.profile, result=result,
        sources=sources, files=file_pins(root.iterdir()), native_completion='succeeded', execution_identity=identity,
        provenance=metadata)
    sha = write(root/'manifest.json', record)
    if current() is not None:
        current().register_execution(owner.KIND, root, identity)
    return owner.publication.verify_publication(root/'manifest.json', expected_sha256=sha)
