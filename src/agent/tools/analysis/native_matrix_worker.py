"""Isolated, repository-controlled Python package dispatch; no user code."""
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import traceback
import time
from datetime import datetime, timezone


class ScientificRuntimeMismatch(RuntimeError):
    pass


def checked_version(package, expected):
    actual = importlib.metadata.version(package)
    if actual != expected:
        raise ScientificRuntimeMismatch(f'{package} {actual} is installed, expected {expected}.')
    return actual


def installed_functions(package, expected, names):
    from native_callable_worker import functions
    version = checked_version(package, expected)
    if package == 'episcanpy':
        checked_version('scanpy', '1.9.8')
    selected = functions(package)
    missing = [name for name in names if name not in selected]
    if missing:
        raise ScientificRuntimeMismatch(f'{package} does not expose {", ".join(missing)}.')
    return version, selected


def operation_parameters(req, receipt, count_slot):
    kwargs = req['kwargs']
    values = dict(kwargs=kwargs, omitted_optional_arguments='native defaults', count_slot=count_slot)
    if 'effective_parameters' in receipt:
        values.update(effective_native_parameters=receipt['effective_parameters'],
                      result_shapes=receipt.get('result_shapes', {}))
    for key in ('input_adaptation', 'graph_inputs', 'parameter_selection', 'native_method_attribution',
                'grouping_summary', 'feature_selection', 'paga_layout', 'diffusion_map', 'diffusion_graph',
                'replaced_incompatible_diffusion_map'):
        if key in receipt:
            values[key] = receipt[key]
    selection = receipt.get('parameter_selection')
    if selection and selection['origin'] == 'automatic':
        values['kwargs'] = dict(kwargs, **{selection['parameter']: selection['selected_value']})
    return values


def returned_data(result):
    """Only ordinary native data, written with AnnData's data-only HDF5 encodings."""
    import numpy as np
    import pandas as pd
    from scipy import sparse
    if isinstance(result, pd.DataFrame):
        intervals = {k: result[k] for k in result if isinstance(result[k].dtype, pd.CategoricalDtype)
                     and isinstance(result[k].cat.categories, pd.IntervalIndex)}
        if intervals:
            return dict(kind='dataframe_with_interval_categories', column_order=result.columns.to_numpy(),
                frame=result.drop(columns=list(intervals)), interval_columns={k: dict(
                    codes=v.cat.codes.to_numpy(), left=v.cat.categories.left.to_numpy(),
                    right=v.cat.categories.right.to_numpy(), closed=v.cat.categories.closed,
                    ordered=v.cat.ordered) for k,v in intervals.items()})
    if isinstance(result, pd.Index):
        return result.to_numpy()
    if isinstance(result, (pd.DataFrame, np.ndarray)) or sparse.issparse(result):
        return result
    if isinstance(result, Mapping):
        if any(not isinstance(k, str) for k in result):
            raise TypeError('Native return mapping requires string keys for faithful HDF5 publication')
        return {k: returned_data(v) for k, v in result.items()}
    if isinstance(result, (list, tuple)):
        return {str(i): returned_data(v) for i, v in enumerate(result)}
    if result is None or isinstance(result, (str, bool, int, float, np.generic)):
        return result
    # SnapATAC2 diff_test returns a Polars table, not an AnnData matrix.
    if type(result).__module__.startswith('polars.') and type(result).__name__ == 'DataFrame':
        return result.to_pandas()
    raise TypeError('Unrepresented native return type: ' + str(type(result)))


def _receipt_default(value):
    # Installed signatures may use immutable mappings (Scanpy metric_kwds).
    # Preserve their exact contents as JSON objects, without stringifying values.
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError('Unsupported native receipt value: ' + type(value).__name__)


def _episcanpy_peak_intervals(adata):
    """Keep epiScanpy's intervals and ordinals with either peak ID syntax."""
    from intervaltree import IntervalTree

    peaks = defaultdict(dict)
    for index, name in enumerate(adata.var_names.tolist()):
        if ':' in name:
            chrom, coordinates = name.rsplit(':', 1)
            start, end = coordinates.split('-')
        else:
            chrom, start, end = name.rsplit('_', 2)
        if chrom not in peaks:
            peaks[chrom] = IntervalTree()
        peaks[chrom].addi(int(start), int(end) + 1, index)
    return peaks


def subsets_features(operation):
    name, kwargs = operation['function_name'], operation['kwargs']
    return (name == 'pp.highly_variable_genes' and kwargs.get('subset')
            or name == 'pp.filter_genes' and kwargs.get('inplace', True))


def invoke_operation(a, req, stage, request_sha, functions):
    """Execute the installed function on the current private scientific object."""
    import anndata as ad
    import numpy as np

    started = time.perf_counter()
    package = req['package']; name = req['function_name']; kwargs = req['kwargs']
    version = req['version']
    # Shared installed callable resolution. Registry method offers and this
    # AI publication's specialized scientific slots remain separate owners.
    from native_clustering import invoke, valid_graphs, graph_record, representation_matches, TARGET_PARAMETERS
    from cell_result import grouping_key, matrix_transform, representation_key
    function = functions[name]
    activity = package == 'episcanpy' and name == 'tl.geneactivity'
    correct_peak_parser = activity and version == '0.4.0'
    call_kwargs = kwargs
    feature_selection = None
    if (proportion := req.get('minimum_cell_proportion')) is not None:
        from fractions import Fraction
        from math import ceil
        minimum = ceil(Fraction(str(proportion)) * a.n_obs)
        call_kwargs = dict(kwargs, min_cells=minimum)
        feature_selection = dict(minimum_cell_proportion=proportion, n_observations=a.n_obs,
                                 min_cells=minimum, observed_value='X > 0')
    activity_source = None
    if activity:
        from native_gene_activity import source_metadata
        implementation = Path(inspect.getsourcefile(function))
        activity_implementation = dict(path=str(implementation.resolve()),
            sha256=hashlib.sha256(implementation.read_bytes()).hexdigest(), size_bytes=implementation.stat().st_size)
        activity_source = source_metadata(stage / 'input.h5ad', req['activity_inputs'],
            slot='raw.X' if kwargs.get('raw') else req['activity_inputs'].get('count_slot', 'X'))
        if kwargs.get('raw'):
            activity_source['raw_current_features_equal'] = (
                a.raw is not None and a.raw.var_names.tolist() == a.var_names.tolist())
        call_kwargs = dict(kwargs, gtf_file=req['gene_anno_path'])
    graphs = req['graph_inputs']
    # A positional marker follows native subsetting, including duplicate labels.
    marker = None
    if subsets_features(req):
        marker = '_agent_source_position'
        while marker in a.var: marker += '_'
        a.var[marker] = np.arange(a.n_vars)
    obs_before, var_before = set(a.obs), set(a.var)
    # SnapATAC2 2.9's KD-tree FFI accepts f64, while EpiZoo publishes
    # f32. Widen only the selected local view for the native call. Every
    # f32 value is exact in f64; preserve the published representation.
    restored_rep = None
    adaptation = None
    if package == 'snapatac2' and name == 'pp.knn' and kwargs.get('method', 'kdtree') == 'kdtree':
        key = kwargs.get('use_rep', 'X_spectral')
        values = a.obsm[key]
        if values.dtype == np.dtype('float32'):
            restored_rep = (key, values)
            a.obsm[key] = values.astype(np.float64)
            adaptation = dict(slot='obsm.' + key, source_dtype='float32', execution_dtype='float64',
                conversion='lossless widening for native KD-tree FFI; original representation restored')
    if correct_peak_parser:
        native_peak_parser = function.__globals__['_peaks_to_IntervalTree']
        function.__globals__['_peaks_to_IntervalTree'] = _episcanpy_peak_intervals
    retained = None
    if candidate := req.get('retained_candidate'):
        path = Path(candidate['path'])
        with path.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != candidate['sha256']:
                raise ValueError('Accepted candidate H5AD bytes changed.')
        retained = (ad.read_h5ad(path), candidate['evidence'], candidate['trial'])
    paga_layout = None
    if package == 'scanpy' and name == 'tl.umap' and kwargs.get('init_pos') == 'paga':
        from scanpy.pl import paga
        if 'pos' not in a.uns.get('paga', {}):
            paga(a, plot=False, show=False)
            paga_layout = 'computed_with_scanpy.pl.paga'
        else:
            paga_layout = 'retained'
    had_paga_positions = 'pos' in a.uns.get('paga', {})
    if name == 'tl.paga' and had_paga_positions:
        # Positions belong to the earlier coarse graph and category axis.
        a.uns['paga'].pop('pos')
    diffmap_graph = req.get('diffusion_graph')
    diffusion_recomputed = False
    selected_graph = None
    if name in ('tl.dpt', 'tl.diffmap'):
        from native_clustering import diffusion_graph
        selected_graph = diffusion_graph(a, kwargs.get('neighbors_key'))
        if name == 'tl.dpt' and 'X_diffmap' in a.obsm:
            incompatible_graph = diffmap_graph is not None and any(
                diffmap_graph.get(field) != selected_graph[field] for field in ('cells_sha256', 'connectivities_sha256'))
            if (incompatible_graph or req.get('inherited_diffusion_map')
                    or a.obsm['X_diffmap'].shape[1] < kwargs.get('n_dcs', 10) or 'diffmap_evals' not in a.uns):
                del a.obsm['X_diffmap']
                a.uns.pop('diffmap_evals', None)
                diffusion_recomputed = True
    had_diffmap = 'X_diffmap' in a.obsm
    if name == 'tl.diffmap' or name == 'tl.dpt' and not had_diffmap:
        diffmap_graph = selected_graph
    if name == 'tl.dpt' and not had_diffmap and kwargs.get('n_dcs', 10) > 15:
        from scanpy.tl import diffmap
        diffmap(a, n_comps=kwargs['n_dcs'], neighbors_key=kwargs.get('neighbors_key'))
    if name == 'pl.paga':
        import matplotlib
        matplotlib.use('Agg')
        call_kwargs = dict(kwargs, show=False, save=False)
    try:
        invoking = time.perf_counter()
        native_started_at = datetime.now(timezone.utc).isoformat()
        font_scope = nullcontext()
        if name.startswith('pl.'):
            from figure_fonts import matplotlib_fonts
            font_scope = matplotlib_fonts()
        with font_scope:
            qualified = []
            if TARGET_PARAMETERS.get((package, name)) == 'resolution':
                # The previous receipt describes this same in-memory object.
                if 'upstream_operation' in req and 'local_layer' not in req:
                    qualified = [r for r in graphs if r['representation_qualified']]
                else:
                    qualified = [r for r in graphs if representation_matches(a, r)]
            result, selection = invoke(function, a, package, name, call_kwargs,
                                       req.get('parameter_selection'), qualified,
                                       require_asw=req.get('require_asw',False), parameter_origin=req.get('parameter_origin'),
                                       target_arguments=req.get('target_arguments'), retained_candidate=retained)
        invoked = time.perf_counter()
        native_finished_at = datetime.now(timezone.utc).isoformat()
    finally:
        if correct_peak_parser:
            function.__globals__['_peaks_to_IntervalTree'] = native_peak_parser
        if restored_rep is not None:
            a.obsm[restored_rep[0]] = restored_rep[1]
    native_type = type(result).__module__ + '.' + type(result).__name__
    if name == 'pl.paga':
        import matplotlib.pyplot as plt
        from figure_fonts import save_figure
        # Native plotting owns edges, thresholds, positions and drawing.
        axes = result[0] if isinstance(result, list) else result
        save_figure(axes.figure if axes is not None else plt.gcf(), stage / 'paga.png', bbox_inches='tight')
        plt.close('all')
        result = None
    independent = result is not None and not isinstance(result, ad.AnnData)
    if isinstance(result, ad.AnnData):
        a = result
    graph = graph_record(a, package, name, kwargs)
    if graph is not None:
        if 'upstream_operation' in req:
            graph['source_operation_sha256'] = req['upstream_operation']
        else:
            graph['source_sha256'] = req['source_sha256']
        graph['visualization'] = graph['representation'] in req.get('visualization_representations', [])
        overwritten = {graph['graph'], graph.get('distance_slot')}
        graphs = [r for r in graphs if r['graph'] not in overwritten]
    graphs = [dict(r, representation_qualified=representation_matches(a, r))
              for r in valid_graphs(a, graphs, require_representation=False)]
    if graph is not None:
        graph['representation_qualified'] = True
        graphs.append(graph)
    axis_positions = None
    if marker is not None:
        axis_positions = dict(cells=list(range(a.n_obs)), features=a.var.pop(marker).tolist())
        var_before.discard(marker)
    slots = []
    if independent:
        # Do not turn inplace=False into a mutation of the scientific slots.
        a.uns['agent_native_return'] = dict(native_type=native_type, value=returned_data(result))
        if name == 'pp.calculate_qc_metrics':
            a.uns['agent_native_return']['axes'] = {'0': 'ordered source cells', '1': 'ordered source features'}
        elif name == 'pp.normalize_total':
            a.uns['agent_native_return']['axes'] = {'X': 'ordered source cells by features', 'norm_factor': 'ordered source cells'}
        slots = ['uns.agent_native_return']
    else:
        slots = ['obs.' + k for k in a.obs if k not in obs_before]
        slots += ['var.' + k for k in a.var if k not in var_before]
        if name in ('tl.pca', 'pp.pca'): slots += ['obsm.X_pca', 'varm.PCs', 'uns.pca']
        elif name == 'pp.neighbors':
            key = kwargs.get('key_added') or 'neighbors'
            slots += ['uns.' + key, 'obsp.' + a.uns[key]['distances_key'], 'obsp.' + a.uns[key]['connectivities_key']]
        elif name == 'tl.diffmap': slots += ['obsm.X_diffmap', 'uns.diffmap_evals']
        elif name == 'tl.dpt':
            slots += ['obs.' + k for k in a.obs if k.startswith('dpt_')]
            if not had_diffmap:
                slots += ['obsm.X_diffmap', 'uns.diffmap_evals']
        elif name == 'tl.tsne': slots += ['obsm.X_tsne', 'uns.tsne']
        elif name == 'tl.umap':
            slots += ['obsm.X_' + kwargs.get('key_added', 'umap')] if package == 'snapatac2' else ['obsm.X_umap', 'uns.umap']
        elif name in ('tl.leiden', 'tl.louvain', 'tl.kmeans', 'tl.hc', 'tl.dbscan'):
            slots += ['obs.' + grouping_key(package, name, kwargs)]
            if package != 'snapatac2' and name in ('tl.leiden', 'tl.louvain'): slots += ['uns.' + name.split('.')[1]]
        elif name == 'tl.paga' or name == 'pl.paga' and kwargs.get('add_pos', True):
            slots += ['uns.paga']
        elif name in ('tl.rank_genes_groups', 'tl.rank_features'):
            wrapper_default='rank_features_groups' if name=='tl.rank_features' else 'rank_genes_groups'
            slots += ['uns.'+(kwargs.get('key_added',wrapper_default) or 'rank_genes_groups')]
        elif name == 'tl.score_genes': slots += ['obs.' + kwargs.get('score_name', 'score')]
        elif name == 'pp.highly_variable_genes':
            slots += ['uns.hvg'] + ['var.' + k for k in a.var if k in ('highly_variable', 'means', 'dispersions', 'dispersions_norm', 'variances', 'variances_norm', 'highly_variable_rank', 'highly_variable_nbatches', 'highly_variable_intersection')]
        elif name == 'pp.tfidf': slots += ['layers.' + kwargs.get('layer_tfidf_key', 'tf-idf')]
        elif name == 'pp.lsi': slots += ['obsm.X_lsi']
        elif name == 'pp.select_features': slots += ['var.selected']
        elif name == 'tl.spectral': slots += ['obsm.X_spectral', 'uns.spectral_eigenvalue']
        elif name == 'pp.knn': slots += ['obsp.distances']
        elif name == 'pp.mnc_correct': slots += ['obsm.' + (kwargs.get('key_added') or kwargs.get('use_rep', 'X_spectral') + '_mnn')]
    if selection and selection.get('strategy') == 'target_count' and selection['status'] == 'unmatched' and selection['parameter'] == 'resolution':
        from target_cluster_count import CANDIDATE_SLOT
        grouping = grouping_key(package, name, kwargs)
        slots = [slot for slot in slots if slot not in ('obs.' + grouping, 'uns.' + name.split('.')[1])]
        slots.extend(['uns.' + CANDIDATE_SLOT] if selection['nearest'] else [])
    representation=representation_key(package,name,kwargs)
    if not independent and representation:
        slots=list(dict.fromkeys([*slots,'obsm.'+representation]))
    layer_semantics = {}; measurement = None
    if activity:
        slots = ['X'] + ['var.' + key for key in a.var]
        measurement = 'episcanpy_gene_domain_sum'
    target, semantics = matrix_transform(package, name, kwargs)
    if not independent and target is not None:
        slots.append(target)
        if target == 'X': measurement = semantics
        elif kwargs.get('layer'): layer_semantics[kwargs['layer']] = semantics
        if name == 'pp.normalize_total':
            layers = kwargs.get('layers') or []
            layers = list(a.layers) if layers == 'all' else layers
            slots += ['layers.' + k for k in layers]
            layer_semantics.update({k: semantics for k in layers})
            if kwargs.get('key_added'): slots += ['obs.' + kwargs['key_added']]
        if name == 'pp.log1p': slots += ['uns.log1p']
        if name == 'pp.scale': slots += ['var.' + k for k in ('mean', 'std') if k in a.var]
    if name == 'pp.tfidf': layer_semantics = {kwargs.get('layer_tfidf_key', 'tf-idf'): 'episcanpy_tfidf'}
    # Native variants may omit auxiliary slots; list only actual outputs.
    slots = sorted(set(s for s in slots if s == 'X' or s.partition('.')[2] in getattr(a, s.partition('.')[0])))
    prepared = time.perf_counter()
    versions = {p: importlib.metadata.version(p) for p in (package, 'anndata', 'numpy', 'scipy', 'scikit-learn')}
    if package == 'episcanpy': versions['scanpy'] = importlib.metadata.version('scanpy')
    source = Path(inspect.getsourcefile(function))
    receipt = dict(completion='succeeded', package=package, function_name=name,
        native_started_at=native_started_at, native_finished_at=native_finished_at,
        timing_seconds=dict(native_preparation=invoking-started, native_call_including_asw=invoked-invoking,
            return_preparation=prepared-invoked),
        request_sha256=request_sha, versions=versions,
        native_signature=str(inspect.signature(function)), native_output_type=native_type, result_slots=slots,
        function_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        measurement=measurement, layer_semantics=layer_semantics)
    effective = {k: p.default for k, p in inspect.signature(function).parameters.items()
        if p.default is not inspect.Parameter.empty}
    effective.update(call_kwargs)
    if paga_layout is not None:
        receipt['paga_layout'] = paga_layout
        if paga_layout != 'retained':
            receipt['result_slots'] = sorted(set(receipt['result_slots']) | {'uns.paga'})
    if name == 'tl.dpt':
        receipt['diffusion_map'] = ('retained' if had_diffmap else 'native_diffmap_for_requested_components'
            if kwargs.get('n_dcs', 10) > 15 else 'native_dpt_fallback')
        if diffusion_recomputed:
            receipt['replaced_incompatible_diffusion_map'] = True
    if diffmap_graph is not None:
        receipt['diffusion_graph'] = diffmap_graph
    if selection and selection.get('strategy') == 'target_count' and selection['selected_value'] is None:
        effective.pop(selection['parameter'], None)
    receipt['effective_parameters'] = effective
    if feature_selection is not None:
        receipt['feature_selection'] = feature_selection
    grouping = grouping_key(package, name, kwargs)
    if grouping and 'obs.' + grouping in slots:
        from categorical import grouping_summary
        receipt['grouping_summary'] = grouping_summary(a.obs[grouping], grouping,
            dbscan=name == 'tl.dbscan' or (package == 'snapatac2' and (selection or {}).get('strategy') == 'target_count'))
    if package=='episcanpy' and name=='tl.rank_features':
        slot=kwargs.get('key_added','rank_features_groups') or 'rank_genes_groups'
        actual=a.uns.get(slot,{}).get('params',{}).get('method')
        if isinstance(actual,str):
            requested=kwargs.get('method')
            receipt['native_method_attribution']=dict(requested_wrapper_method=requested,executed_method=actual,
                conflict='method' in kwargs and requested!=actual)
    if activity:
        receipt['gene_activity_source'] = activity_source
        receipt['inherited_slots'] = activity_source['slots']
        receipt['implementation'] = [activity_implementation]
        if correct_peak_parser:
            receipt['gene_activity_peak_parser'] = _episcanpy_peak_intervals.__name__
    if selection is not None:
        if package=='episcanpy' and name=='tl.louvain' and kwargs.get('flavor','vtraag')=='vtraag' and selection['selected_value'] is None:
            from louvain import RBConfigurationVertexPartition
            default=inspect.signature(RBConfigurationVertexPartition).parameters['resolution_parameter'].default
            selection['native_method_parameters']={'resolution':default}
        receipt['parameter_selection'] = selection
    if graphs:
        receipt['graph_inputs'] = graphs
    if adaptation is not None:
        receipt['input_adaptation'] = adaptation
    receipt['result_shapes'] = {s: list(getattr(a, s.partition('.')[0])[s.partition('.')[2]].shape)
        for s in slots if s.startswith(('obsm.', 'obsp.'))}
    if axis_positions is not None: receipt['source_axis_positions'] = axis_positions
    return a, receipt


def local_matrix(handle, slot, positions):
    from anndata.io import sparse_dataset
    import h5py
    matrix = handle[slot]
    return (sparse_dataset(matrix) if isinstance(matrix, h5py.Group) else matrix)[positions, :]


def read_local_peaks(projection):
    """Read only the slots used by the local peak refinement."""
    import anndata as ad
    from anndata.io import read_elem
    import h5py
    import pandas as pd
    try:
        import hdf5plugin
    except ImportError:
        pass

    with h5py.File(projection['path'], 'r') as handle:
        positions = projection['positions']
        obs = read_elem(handle['obs']).iloc[positions]
        if obs.index.tolist() != projection['cell_ids']:
            raise ValueError('Local projection differs from the selected ordered cells')
        # The local native calls consume obs identifiers, peak identifiers,
        # exact X, and any named mask or representation supplied to a call.
        obs = obs.iloc[:, :0]
        var = read_elem(handle['var'])
        x = local_matrix(handle, projection['count_slot'], positions)
        representations = {}
        for key in projection['representations']:
            if key in handle.get('obsm', {}):
                values = read_elem(handle['obsm'][key])
                representations[key] = values.iloc[positions] if isinstance(values, pd.DataFrame) else values[positions]
    return ad.AnnData(X=x, obs=obs, var=var, obsm=representations,
                      uns={'matrix_semantics': projection['measurement']})


def check_operation(a, receipt, cells, features):
    import numpy as np
    from scipy import sparse

    positions = receipt.get('source_axis_positions')
    if positions is not None:
        indices = positions['features']
        if (positions['cells'] != list(range(len(cells))) or indices != sorted(set(indices))
                or any(type(i) is not int or not 0 <= i < len(features) for i in indices)):
            raise ValueError('Invalid native subset source positions')
    expected = features if positions is None else features.take(positions['features'])
    if not a.obs_names.equals(cells) or features is not None and not a.var_names.equals(expected):
        raise ValueError('Native operation changed the ordered input axes')
    for slot in receipt['result_slots']:
        group, _, key = slot.partition('.')
        if group in ('X', 'layers', 'obsm', 'varm', 'obsp'):
            value = a.X if group == 'X' else getattr(a, group)[key]
            values = value.data if sparse.issparse(value) else np.asarray(value)
            if values.dtype.kind not in 'biufc':
                raise ValueError('Native numeric result changed representation')


def compare_source_x(a, original_sha, path, positions):
    """Only a subset or storage change needs the original values again."""
    import h5py
    import numpy as np
    from anndata._io.specs import read_elem
    from scipy import sparse
    from native_clustering import array_sha

    with h5py.File(path, 'r') as source:
        original = read_elem(source['X'])
    if array_sha(original) != original_sha:
        raise ValueError('Native input changed during execution')
    if positions is not None:
        original = original[:, positions['features']]

    def canonical(value):
        matrix = sparse.csr_matrix(value, copy=False)
        if not matrix.has_canonical_format or np.count_nonzero(matrix.data) != matrix.nnz:
            matrix = matrix.copy()
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
            matrix.sort_indices()
        return matrix

    before, after = canonical(original), canonical(a.X)
    if (before.shape != after.shape or not np.array_equal(before.indptr, after.indptr)
            or not np.array_equal(before.indices, after.indices)
            or not np.array_equal(before.data, after.data, equal_nan=True)):
        raise ValueError('Native annotation/embedding function changed source X')


def write_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, default=_receipt_default))
    temporary.replace(path)


def main(request_path):
    started = time.perf_counter()
    raw = Path(request_path).read_bytes()
    req = json.loads(raw)
    stage = Path(req['stage'])
    request_sha = hashlib.sha256(raw).hexdigest()
    sys.path.insert(0, str(Path(__file__).parent))
    from native_clustering import ExplicitASWUnavailable, RequiredClusterCount

    operations = req.get('operations', [req])
    progress = Path(req['operation_progress']) if 'operation_progress' in req else None
    operation_index = 0
    completed = []
    try:
        import anndata as ad

        _, functions = installed_functions(req['package'], req['version'], [op['function_name'] for op in operations])
        projection = req.get('local_peaks')
        direct = req.get('direct_input')
        if projection:
            a = read_local_peaks(projection)
        elif direct:
            try:
                import hdf5plugin
            except ImportError:
                pass
            a = ad.read_h5ad(direct['path'])
            a.strings_to_categoricals()
            a.uns['matrix_semantics'] = direct['measurement']
        else:
            a = ad.read_h5ad(stage / 'input.h5ad')
        from native_clustering import array_sha, valid_graphs
        from cell_result import matrix_transform
        continuous = len(operations) > 1
        gene_activity = req['package'] == 'episcanpy' and req['function_name'] == 'tl.geneactivity'
        # Standalone subsets compare X against the selected source columns.
        retained = not gene_activity and all(
            matrix_transform(op['package'], op['function_name'], op['kwargs'])[0] != 'X'
            and not (continuous and subsets_features(op)) for op in operations)
        matrix_sha = array_sha(a.X) if (projection or retained) and a.X is not None else None
        source_measurement = a.uns.get('matrix_semantics')
        loaded = time.perf_counter()
        receipts = []
        graphs = valid_graphs(a, operations[0].get('graph_inputs', []), require_representation=False)
        diffmap_graph = operations[0].get('diffusion_graph')
        visualizations = set(operations[0].get('visualization_representations', []))
        for operation_index, operation in enumerate(operations):
            name = operation['function_name']
            if any(Path(path).is_file() for path in req.get('cancellation_files', ())):
                write_json(progress, dict(index=operation_index, function_name=name,
                    status='cancelled_between_operations', completed=completed))
                return 1
            if progress:
                write_json(progress, dict(index=operation_index, function_name=name, status='running',
                    completed=completed))
            if operation_index and projection and (layer := operation.get('local_layer')):
                import h5py
                if array_sha(a.X) != matrix_sha:
                    raise ValueError('Local refinement changed its retained peak data')
                with h5py.File(projection['path'], 'r') as handle:
                    a.X = local_matrix(handle, layer['slot'], projection['positions'])
                a.uns['matrix_semantics'] = layer['measurement']
                matrix_sha = array_sha(a.X)
            before_cells, before_features = a.obs_names, a.var_names
            predecessor = {}
            if receipts:
                encoded = json.dumps(receipts[-1], sort_keys=True, default=_receipt_default).encode()
                predecessor['upstream_operation'] = hashlib.sha256(encoded).hexdigest()
            a, receipt = invoke_operation(a, dict(operation, **predecessor, graph_inputs=graphs,
                diffusion_graph=diffmap_graph,
                visualization_representations=sorted(visualizations)), stage, request_sha, functions)
            receipt.update(predecessor)
            receipt.update(n_cells=a.n_obs, n_features=a.n_vars)
            if projection:
                receipt['local_peak_sha256'] = matrix_sha
            if receipt.get('source_axis_positions') is not None and not (
                    operation['package'] == 'scanpy' and subsets_features(operation)):
                raise ValueError('Unexpected native axis change')
            check_operation(a, receipt, before_cells, None if gene_activity else before_features)
            if receipt['measurement']:
                a.uns['matrix_semantics'] = receipt['measurement']
            if receipt['layer_semantics']:
                a.uns.setdefault('layer_semantics', {}).update(receipt['layer_semantics'])
            graphs = receipt.get('graph_inputs', [])
            diffmap_graph = receipt.get('diffusion_graph')
            visualizations.difference_update(slot[5:] for slot in receipt['result_slots'] if slot.startswith('obsm.'))
            if name == 'tl.umap':
                from cell_result import representation_key
                if coordinate := representation_key(operation['package'], name, operation['kwargs']):
                    visualizations.add(coordinate)
            receipts.append(receipt)
            completed.append(dict(function_name=name, started_at=receipt['native_started_at'],
                finished_at=receipt['native_finished_at'],
                seconds=receipt['timing_seconds']['native_call_including_asw']))
        writing = time.perf_counter()
        if matrix_sha is not None:
            if a.X is None:
                raise ValueError('Native operation changed the retained source X')
            positions = receipt.get('source_axis_positions')
            # A graph qualified against the full current X has just hashed it.
            current_sha = next((r['representation_sha256'] for r in graphs
                                if r['representation_qualified'] and r['representation'] == 'X'
                                and r.get('representation_slot') == 'X'
                                and r['dimensions'] is None and not r.get('execution_dtype')), None)
            if positions is not None or (current_sha or array_sha(a.X)) != matrix_sha:
                if projection or continuous:
                    raise ValueError('Native execution unit changed the retained source matrix')
                compare_source_x(a, matrix_sha, direct['path'] if direct else stage / 'input.h5ad', positions)
        if projection:
            a.X = None
        elif continuous:
            a.uns['agent_native_invocation'] = dict(function=operation['package'] + '.' + name,
                source_sha256=operations[0]['source_sha256'], source_measurement=source_measurement,
                parameters_json=json.dumps(operation_parameters(operation, receipt, 'X'), default=_receipt_default),
                annotation_policy='Retained source annotations and reductions are not recomputed; native-written slots replace existing values.')
        a.write_h5ad(stage / 'result.h5ad')
        written = time.perf_counter()
        if operation['package'] == 'episcanpy' and name == 'tl.geneactivity':
            from native_gene_activity import axis_identity
            receipt['gene_activity_axes'] = axis_identity(stage / 'result.h5ad')
        receipt['timing_seconds'].update(import_and_input_loading=loaded-started, h5ad_writing=written-writing)
        if len(receipts) > 1:
            receipt = dict(receipt, operations=receipts)
            if projection:
                receipt['local_peak_sha256'] = matrix_sha
        if progress:
            write_json(progress, dict(index=operation_index, function_name=name, status='completed',
                completed=completed))
        write_json(stage / 'native-receipt.json', receipt)
    except Exception as exc:
        error = dict(message=str(exc), type=type(exc).__name__)
        if len(operations) > 1:
            error.update(operation_index=operation_index, function_name=operations[operation_index]['function_name'])
        if progress:
            write_json(progress, dict(index=operation_index, function_name=operations[operation_index]['function_name'],
                status='failed', completed=completed))
        if isinstance(exc, (RequiredClusterCount, ExplicitASWUnavailable)):
            error.update(parameter_selection=exc.evidence, request_sha256=request_sha)
        write_json(stage / 'native-error.json', error)
        traceback.print_exc()
        return 1
    return 0


def parameter_metadata(package, name):
    """Signature/default introspection only; never loads researcher data."""
    import importlib
    sys.path.insert(0, str(Path(__file__).parent))
    from native_callable_worker import signature_metadata

    def parameters(module):
        fn = importlib.import_module(module)
        for component in name.split('.'):
            fn = getattr(fn, component)
        return signature_metadata(fn)

    metadata = parameters(package)
    if package == 'episcanpy' and name in ('pp.neighbors', 'tl.tsne'):
        # These unannotated wrappers forward their operands. Keep the outer
        # signature and defaults, and use the delegated data-only editor types.
        delegated = parameters('scanpy')
        for key, field in metadata.items():
            editor = delegated.get(key, {})
            for hint in ('editor_types', 'editor_choices', 'nullable'):
                if hint in editor:
                    field.setdefault(hint, editor[hint])
    return metadata


if __name__ == '__main__':
    if sys.argv[1] == '--parameters':
        print(json.dumps(parameter_metadata(sys.argv[2], sys.argv[3])))
    elif sys.argv[1] == '--runtime-check':
        sys.path.insert(0, str(Path(__file__).parent))
        package, version, *names = sys.argv[2:]
        installed_functions(package, version, names)
        if package in ('episcanpy', 'scanpy'):
            import anndata
            import igraph
            import leidenalg
            import umap
        print(f'{package} {version} · {", ".join(names)}')
    else:
        sys.exit(main(sys.argv[1]))
