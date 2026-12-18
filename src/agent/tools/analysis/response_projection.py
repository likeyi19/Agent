"""One joint fit over compatible EpiAgent CLS vectors, independent of evaluation."""
from pathlib import Path
import time

import anndata as ad
import numpy as np
import pandas as pd

from agent.tools._file_identity import checked_file, pins as file_pins, snapshots, unchanged
from agent.tools.data.authority_context import current
from .sequence_prediction import library, write


def state_projection(vectors, states, cell_ids, seed):
    import umap
    x = np.vstack(vectors)
    result = dict(states=states, cell_ids=cell_ids, random_state=seed, method='Joint UMAP')
    if len(x) < 3 or len(np.unique(x, axis=0)) < 2:
        result.update(method='Unavailable', reason='Joint UMAP needs at least three rows and two distinct embeddings')
        return result
    neighbors = min(15, len(x) - 1)
    projection = umap.UMAP(n_neighbors=neighbors, init='random', random_state=seed, n_jobs=1)
    try:
        coords = projection.fit_transform(x)
        if not np.isfinite(coords).all():
            raise ValueError('Nonfinite UMAP coordinates')
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result.update(method='Unavailable', reason=str(exc))
    else:
        result.update(coordinates=coords, n_neighbors=neighbors)
    return result


def populations(prediction, observed=None):
    pt = prediction.uns.get('matrix_semantics') == 'pt_predicted_tfidf'
    if not pt and prediction.uns.get('matrix_semantics') != 'osp_predicted_tfidf':
        raise ValueError('Select published OSP or PT predictions')
    info = prediction.uns['pt_prediction' if pt else 'osp_prediction']
    source = info['source_sha256']
    ids = prediction.obs.query_cell_id.to_numpy() if pt else prediction.obs_names.to_numpy()
    genes = prediction.obs.target_gene.to_numpy() if pt else np.full(len(ids), info['query_stimulated_label'])
    if not len(ids) or not pd.MultiIndex.from_arrays([ids,genes]).is_unique or pd.isna(ids).any() or pd.isna(genes).any():
        raise ValueError('Expected distinct source cell and condition pairs')
    controls = np.asarray(prediction.obsm['X_epiagent_control' if pt else 'X_epiagent_resting'])
    predicted = np.asarray(prediction.obsm['X_epiagent_pt' if pt else 'X_epiagent_osp'])
    unique = ids
    if pt:
        codes, unique = pd.factorize(ids, sort=False)
        first = np.flatnonzero(~pd.Index(ids).duplicated())
        shared = controls[first]
        if not np.array_equal(controls, shared[codes]):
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
    from .prediction_evaluation import _prepare_native_reference
    from .perturbation_panel import identities, vocabulary, hgnc_resource
    from agent.tools.models import epiagent, epiagent_osp, epiagent_pt
    from agent.tools.models.epiagent_rdi import prepare_sentences
    from agent.tools.data.model_ccre_matrix import _vocabulary
    from . import cell_representation as rep
    info = parent['provenance']
    catalog = library()
    model_path = parent['arguments']['trained_model_path']
    model_sha = parent['arguments']['trained_model_sha256']
    owner = rep.OWNERS[rep.PT_TRAIN if pt else rep.OSP_TRAIN]
    manifest, trained = owner.publication.selected(model_path, model_sha)
    training = manifest['training']
    checked_file(trained['model_path'], trained['model_sha256'])
    if (info['checkpoint_sha256'] != trained['model_sha256'] or
            info['trained_model_sha256' if pt else 'trained_manifest_sha256'] != model_sha):
        raise ValueError('Changed prediction encoder')
    pins.update({model_path:model_sha, trained['model_path']:trained['model_sha256']})
    reference = ad.read_h5ad(path, backed='r')
    try:
        original = checksum == info['source_sha256']
        options = dict(args)
        if original:
            options.setdefault('reference_assembly', info['assembly'])
            options.setdefault('reference_matrix_semantics', info.get('input_measurement'))
        data, _, extra = _prepare_native_reference(pred, reference, options, checksum, catalog, pt=pt)
        pins.update(extra)
        if not extra:
            vocab = catalog.get(info['model_resource'])['resource']['files']['vocabulary']
            checked_file(vocab['path'], info['vocabulary_sha256'])
            pins[vocab['path']] = info['vocabulary_sha256']
            if not data.var_names.equals(_vocabulary(vocab['path'])[1]):
                raise ValueError('Measured states require the full ordered native cCRE axis')
        if (not pt and not data.var_names.equals(pred.var_names)
                or data.uns.get('preprocessing', 'epiagent.preprocessing.global_TFIDF') != 'epiagent.preprocessing.global_TFIDF'
                or data.uns.get('model_resource',info['model_resource']) != info['model_resource'] or
                not data.obs_names.is_unique or any(data.uns.get(k) != info[k]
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
        selected = data[rows]
        selected = selected.to_memory() if selected.isbacked else selected.copy()
    finally:
        reference.file.close()
    _, sentences = prepare_sentences(selected, None, dict(preparation='ordered_native_tfidf'))
    device = info['device']
    model = (epiagent_pt.load_model(Path(trained['model_path']), training['graph'], training['decoder_features'],
                                    device, from_backbone=False) if pt else
             epiagent_osp.load_model(trained['model_path'], training['architecture'], device, from_backbone=False))
    vectors = epiagent.embed(model, sentences, device=device, batch_size=info['batch_size'],
        max_length=info['max_length'], is_random=True, phase='stimulated_embeddings')
    return selected.obs_names, labels.iloc[rows].to_numpy(), vectors.astype('f4'), checksum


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


def execute(args, identity):
    from . import cell_representation as rep
    from importlib.metadata import version
    start = time.monotonic()
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Select an empty projection directory')
    path = Path(args['input_path'])
    source = path.with_name('manifest.json')
    reference = measured_reference(args)
    before = snapshots([path, source, *([reference] if reference else [])])
    sources = file_pins(before)
    pins = {item['path']:item['sha256'] for item in sources}
    pred = ad.read_h5ad(path, backed='r')
    try:
        pt = pred.uns.get('matrix_semantics') == 'pt_predicted_tfidf'
        publication = rep.OWNERS[rep.PT_PREDICT if pt else rep.OSP_PREDICT].publication
        manifest, pin = publication.load(source, pins[str(source)])
        accepted = publication.result(manifest, source, pin)
        if accepted['analysis_path'] != str(path) or accepted['analysis_sha256'] != pins[str(path)]:
            raise ValueError('Select the exact published prediction')
        info = manifest['provenance']
        seed = args.get('seed', info['seed'])
        observed = None
        if reference:
            np.random.seed(seed)
            observed = measured(pred, reference, pins[str(reference)], args, manifest, pins, pt)
        frame, vectors = populations(pred, observed)
    finally:
        pred.file.close()
    fit = state_projection(vectors, frame.state.tolist(), frame.source_cell.tolist(), seed)
    if 'coordinates' not in fit:
        raise ValueError(fit['reason'])
    xy = fit['coordinates']
    draw(frame, xy, root, seed)
    metadata = dict(seed=seed, state_counts=frame.state.value_counts().to_dict(),
        plotted_rows=len(frame), missing_coordinates=0, n_neighbors=fit['n_neighbors'], method=fit['method'], umap_version=version('umap-learn'),
        checkpoint_sha256=info['checkpoint_sha256'], prediction_sha256=pins[str(path)], init='random',
        repeated_coordinates=len(frame)-len(np.unique(xy,axis=0)), draw_order='seeded permutation')
    ad.AnnData(obs=frame, obsm={'X_umap':xy}, uns={'projection':metadata}).write_h5ad(root/'states.h5ad')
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
