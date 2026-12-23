"""Read fixed RDI representations and publish only requested downstream comparisons."""
from importlib import metadata
from pathlib import Path

import anndata as ad
from anndata.io import read_elem
import h5py
import numpy as np
from scipy import sparse

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import current
from .categorical import selected_observations
from .clustering_evaluation import CLUSTER_METRICS, _cluster_scores, _normalized_labels, _software_versions
from .figure_fonts import optional_plot
from .native_publication import NativePublication
from .sequence_prediction import write

TOOL = 'evaluate_reference_integration'
KIND = 'reference_integration_evaluation'
CONTRACT = KIND + '.v1'
VERIFIER = dict(id='agent.' + KIND, compatibility_version='1')
KEYS = dict(integrated='X_epiagent_rdi', initial='X_epiagent_initial', zero_shot='X_epiagent_zero_shot', pca='X_epiagent_rdi_pca')
METRICS = (*CLUSTER_METRICS, 'kBET', 'iLISI')
DELIVERY_FILES = {
    'metrics.json': ('Integration comparison and settings', 'application/json'),
    'comparison.h5ad': ('Evaluation annotations and derived analyses', 'application/x-hdf5'),
    'rdi-metrics.png': ('Selected integration metrics', 'image/png'),
    'rdi-batch.png': ('Reference representations by batch', 'image/png'),
    'rdi-cell-types.png': ('Reference representations by annotation', 'image/png'),
}
FIGURES = tuple((name, Path(name).stem) for name in DELIVERY_FILES if name.endswith('.png'))
RESULT_FIELDS = dict(status=(str,), n_cells=(int,), manifest_path=(str,), manifest_sha256=(str,),
                     analysis_path=(str,), analysis_sha256=(str,), metrics_path=(str,), metrics_sha256=(str,))


def _selection(value, domain):
    items = value.split(',') if isinstance(value, str) else value
    choices = {key.lower(): key for key in domain}
    try:
        selected = tuple(dict.fromkeys(choices[item.strip().lower()] for item in items))
    except (KeyError, AttributeError, TypeError):
        selected = ()
    if not selected:
        raise ValueError('Select one or more of ' + ', '.join(domain))
    return selected


def _files(value):
    args = value['arguments']
    files = ['metrics.json', 'comparison.h5ad']
    if value['profile'] == digest([KIND, 1]) and 'umap' in _selection(args['metrics'], (*METRICS, 'umap')):
        files.append('rdi-batch.png')
        if args.get('label_key'):
            files.append('rdi-cell-types.png')
    if value['profile'] == publication.profile and args.get('plot', True):
        allowed = dict(FIGURES) if args.get('plot_umap', True) else {'rdi-metrics.png'}
        files.extend(name for name in allowed if any(Path(pin['path']).name == name for pin in value['files']))
    return files


def arguments(values):
    return _serialize({key: str(value) if isinstance(value, Path) else value for key, value in values.items()})


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT, profile=digest([KIND, 3]),
    historical_profiles=(digest([KIND, 1]), digest([KIND, 2])),
    verifier=VERIFIER, files=_files, arguments=arguments, outputs=dict(metrics='metrics.json', analysis='comparison.h5ad'))
result, verify_result = publication.result, publication.verify_result


def reference_slots(handle):
    from .peak_h5ad import metadata_item
    stored = {name: key for name, key in KEYS.items()
              if metadata_item(handle, 'obsm/' + key) is not None}
    if not stored:
        return {}
    return dict(representations=stored, has_tfidf_slot=metadata_item(handle, 'uns/epiagent_rdi/tfidf_slot') is not None)


def representations(args):
    if key := args.get('use_rep'):
        if args.get('representations') or '/' in key:
            raise ValueError('Choose one exact embedding slot or a set of named representations.')
        return {key: key}
    return {name: KEYS[name] for name in _selection(args.get('representations', 'integrated'), KEYS)}


def prepare_operation(args, context):
    from agent.orchestration.scientific_inputs import ScientificInputRequired, parameter_requirements, ScientificDiagnostic
    if 'metrics' not in args:
        return args
    try:
        metrics = _selection(args['metrics'], METRICS)
        representations(args)
    except ValueError as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    missing = []
    if not args.get('label_key') and set(metrics).intersection((*CLUSTER_METRICS, 'kBET')):
        missing.append('label_key')
    if not args.get('batch_label') and set(metrics).intersection(('iLISI', 'kBET')):
        props = context.properties(args.get('input_path'), ('reference_batch',))
        if 'reference_batch' in props and not props['reference_batch']:
            missing.append('batch_label')
    if missing:
        raise ScientificInputRequired(*parameter_requirements(context.tool, missing), bindings=args)
    return args


def evaluate_reference_integration(input_path, output_dir, metrics, *, representations=None, use_rep=None, batch_label=None, neighbors_key=None,
                                   label_key=None, resolution=None, target_cluster_count=None, seed=None,
                                   plot=True, plot_umap=True, umap_seed=None):
    return execute({k: v for k, v in locals().items() if v is not None})


def execute(values, execution_identity=None):
    args = arguments(values)
    return call(TOOL, dict(values=args, execution_identity=execution_identity), lambda: _execute(args, execution_identity))


def _execute(args, execution_identity):
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Evaluation requires an empty result directory')
    before = snapshots([args['input_path']])
    sources = pins(list(before))
    with h5py.File(args['input_path'], 'r') as handle:
        comparison, summary = reference_integration_evaluation(handle, args)
    comparison.write_h5ad(root / 'comparison.h5ad')
    write(root / 'metrics.json', summary)
    from agent.tools.models.scientific_figures import metric_rows
    rows = metric_rows(summary['representations'], METRICS)
    if args.get('plot', True):
        with optional_plot(root):
            from agent.tools.models.scientific_figures import metric_comparison, save
            fig = metric_comparison(rows)
            if fig is not None:
                save(fig, root, 'rdi-metrics.png')
        if args.get('plot_umap', True):
            for field, name in ((summary['batch_label'], 'rdi-batch.png'), (summary['label_key'], 'rdi-cell-types.png')):
                if field in comparison.obs:
                    with optional_plot(root):
                        _plot_layouts(comparison, summary['representations'], field, root, name)
    manifest = dict(arguments=args, result=dict(status='success', n_cells=comparison.n_obs), has_scores=bool(rows),
                    sources=sources, files=pins(root.iterdir()), contract=CONTRACT, profile=publication.profile,
                    execution_identity=execution_identity, native_completion='succeeded')
    unchanged(before)
    path = root / 'manifest.json'
    checksum = write(path, manifest)
    if current() is not None:
        current().register_execution(KIND, root, execution_identity)
    return publication.verify_publication(path, expected_sha256=checksum)


def _batch_score(name, view, key):
    if name == 'iLISI' and view.n_obs <= 90:
        return 'Too few cells for scIB k0=90.'
    try:
        import scib
        if name == 'kBET':
            value = scib.metrics.kBET(view, batch_key='batch', label_key='annotation', type_='embed',
                                      embed=key, scaled=True, return_df=False, verbose=False)
        else:
            value = scib.metrics.ilisi_graph(view, batch_key='batch', type_='embed', use_rep=key,
                                             k0=90, subsample=None, scale=True, n_cores=1, verbose=False)
    except (ImportError, OSError) as exc:
        dependency = 'R kBET, rpy2 and anndata2ri' if name == 'kBET' else 'the graph-LISI executable'
        return f'Unavailable ({type(exc).__name__}). Check scIB and {dependency}.'
    return float(value) if np.isfinite(value) else 'Native scIB returned a nonfinite score.'


def _reference_leiden(view, seed, resolution, target):
    """Fixed resolution unless the researcher supplied an independent target count."""
    import scanpy as sc

    def count(value):
        sc.tl.leiden(view, resolution=float(value), random_state=seed, key_added='leiden', flavor='leidenalg')
        return int(view.obs['leiden'].nunique())

    if target is None:
        return dict(resolution=resolution, n_clusters=count(resolution))
    previous = None
    for value in np.arange(1, 161) / 20:
        observed = count(value)
        if observed == target:
            return dict(resolution=float(value), n_clusters=observed)
        if previous and (previous[1] - target) * (observed - target) < 0:
            for candidate in np.linspace(previous[0], value, 51)[1:-1]:
                if count(candidate) == target:
                    return dict(resolution=float(candidate), n_clusters=target)
        previous = value, observed
    return dict(unavailable=f'No matching Leiden resolution for {target} clusters within the recorded search.')


def _pca(handle, link, seed, summary):
    import scanpy as sc
    slot = link.get('tfidf_slot')
    if slot == 'X' and link['preparation'] == 'ordered_native_tfidf':
        matrix = handle['X']
    elif slot == 'X_epiagent_rdi_tfidf':
        matrix = handle['obsm'][slot]
    else:
        raise ValueError('Select the original integrated reference to compute a new PCA baseline.')
    values = sparse.csr_matrix(read_elem(matrix))
    if not np.isfinite(values.data).all() or (values.data < 0).any():
        raise ValueError('Invalid reference TF-IDF')
    selected = np.argsort(np.asarray(values.sum(axis=0)).ravel())[-50000:]
    baseline = ad.AnnData(values[:, selected])
    dimensions = min(50, min(baseline.shape) - 1)
    sc.pp.pca(baseline, n_comps=dimensions, random_state=seed)
    summary.update(pca_features=len(selected), pca_dimensions=dimensions, pca_source='native_tfidf')
    return baseline.obsm['X_pca']


def _plot_layouts(data, keys, field, root, name):
    import scanpy as sc
    from agent.tools.models.scientific_figures import panels, save, umap_point_size
    fitted = [key for key in keys if key + '_umap' in data.obsm]
    if not fitted:
        return
    fig, axes = panels(len(fitted), width=4.4)
    for key, ax in zip(fitted, axes):
        sc.pl.embedding(data, basis=key + '_umap', size=umap_point_size(data.n_obs), color=field,
                        title=key, ax=ax, legend_loc='right margin' if ax is axes[-1] else None, show=False)
    fig.suptitle(f'Reference integration by {field} · independent UMAP spaces')
    save(fig, root, name)


def reference_integration_evaluation(handle, args):
    from .peak_h5ad import inspect
    from .native_clustering import layout_graphs, load_graph, umap_layout
    inspect(handle, require_matrix=False, storage_only=True)
    metrics = _selection(args['metrics'], METRICS)
    selected = representations(args)
    cluster = [name for name in metrics if name in CLUSTER_METRICS]
    batch_scores = [name for name in metrics if name in ('kBET', 'iLISI')]
    label = args.get('label_key')
    if (cluster or 'kBET' in metrics) and not label:
        raise ValueError('Select reference annotations for clustering agreement or stratified kBET.')
    link = next((read_elem(handle[key]) for key in ('uns/epiagent_rdi','uns/epiagent_matching') if key in handle), {})
    batch = args.get('batch_label') or link.get('batch_label')
    if batch_scores and not batch:
        raise ValueError('Select a batch column for batch mixing.')
    seed = args.get('seed', int(link.get('seed', 0)))
    layout = args.get('plot', True) and args.get('plot_umap', True)
    required = ([batch] if batch_scores else []) + ([label] if cluster or 'kBET' in metrics else [])
    obs = selected_observations(handle, required)
    if layout:
        extra = [k for k in (batch, label) if k and k not in obs and k in handle['obs'].attrs['column-order']]
        if extra:
            with optional_plot():
                for field in extra:
                    obs[field] = read_elem(handle['obs'][field])
    if not obs.index.is_unique or not all(obs.index):
        raise ValueError('Expected distinct ordered reference cells')
    if cluster or 'kBET' in metrics:
        if label == batch:
            raise ValueError('Choose biological annotations distinct from the batch field.')
        truth = _normalized_labels(obs[label], source=label)
    if batch_scores:
        if obs[batch].isna().any() or obs[batch].nunique() < 2:
            raise ValueError('Batch mixing requires complete labels for multiple batches.')
    summary = dict(versions=dict(_software_versions(), scanpy=metadata.version('scanpy')),
                   seed=seed, batch_label=batch, label_key=label, representations={})
    target = args.get('target_cluster_count')
    if cluster:
        summary['versions']['leidenalg'] = metadata.version('leidenalg')
        summary['flavor'] = 'leidenalg'
        if 'nmi' in cluster or 'ami' in cluster:
            summary['average_method'] = 'arithmetic'
        if target is not None:
            if 'resolution' in args:
                raise ValueError('Choose either a fixed resolution or a target cluster count.')
            summary['leiden_scan'] = dict(target=target, min=0.05, max=8., step=0.05, crossing_step=0.001)
    if batch_scores:
        try:
            summary['versions']['scib'] = metadata.version('scib')
        except metadata.PackageNotFoundError:
            summary['versions']['scib'] = None
        summary['scib'] = dict(type='embed', scaled=True)
        if 'iLISI' in metrics:
            summary['scib'].update(k0=90, subsample=None, n_cores=1)
    # Only new derivatives travel with the scores. The input remains selectable.
    output = ad.AnnData(obs=obs)
    graph = args.get('neighbors_key')
    if graph and (len(selected) != 1 or '/' in graph):
        raise ValueError('Select one representation and its Scanpy neighborhood for Leiden.')
    for name, key in selected.items():
        stored = 'obsm/' + key in handle
        view = ad.AnnData(obs=obs[[]].copy())
        if not graph or batch_scores:
            if name == 'pca' and not stored:
                embedding = _pca(handle, link, seed, summary)
                output.obsm[key] = embedding
                output.uns['epiagent_rdi'] = dict(pca_seed=seed, seed=seed)
            else:
                if not stored:
                    raise ValueError(f'The selected reference has no stored {name} representation.')
                embedding = read_elem(handle['obsm'][key])
                if name == 'pca':
                    summary.update(pca_source='stored', pca_dimensions=embedding.shape[1],
                                   pca_seed=int(link['pca_seed']) if 'pca_seed' in link else None)
            if embedding.ndim != 2 or not np.isfinite(embedding).all():
                raise ValueError('Invalid reference representation')
            view.obsm[key] = embedding.astype(np.float32, copy=False)
        if batch_scores:
            view.obs['batch'] = obs[batch].astype('category')
        if cluster or 'kBET' in metrics:
            view.obs['annotation'] = obs[label].astype('category')
        scores = summary['representations'][key] = {}
        if cluster:
            if graph:
                params = load_graph(handle, view, graph, key)
                scores.update(neighbors_key=graph, neighbors=int(params['n_neighbors']))
            else:
                import scanpy as sc
                neighbors = min(10 if name == 'pca' else 15, view.n_obs - 1)
                scores['neighbors'] = neighbors
                sc.pp.neighbors(view, n_neighbors=neighbors, use_rep=key, random_state=seed)
            scores.update(_reference_leiden(view, seed, args.get('resolution', 1.), target))
            if 'unavailable' not in scores:
                field = key + '_leiden'
                if field in obs:
                    raise ValueError('Clustering field conflicts with selected reference annotation')
                output.obs[field] = view.obs['leiden']
                scores.update(_cluster_scores(truth, view.obs['leiden'], cluster))
        for metric in batch_scores:
            scores[metric] = _batch_score(metric, view, key)
        if layout and (label in obs or batch in obs):
            from .categorical import layout_values
            slot = key + '_umap'
            with optional_plot():
                if 'obsm/' + slot in handle:
                    xy = layout_values(handle, slot, view.n_obs)
                else:
                    if not cluster:
                        available = layout_graphs(handle, graph, key)
                        if len(available) == 1:
                            load_graph(handle, view, available[0], key)
                        elif graph or available:
                            continue
                    xy = umap_layout(view, key, args.get('umap_seed', seed), 10 if name == 'pca' else 15)
                output.obsm[slot] = xy
    return output, summary
