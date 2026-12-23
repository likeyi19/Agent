"""Native clustering parameter selection inside the shared matrix worker.

Native packages own clustering and sklearn owns silhouette. Selection uses
verified graph descriptions. Layouts can use a supplied Scanpy neighborhood.
"""
from copy import deepcopy
import hashlib
import inspect
import json

ELIGIBLE = {
    ('snapatac2', 'tl.leiden'): 'resolution',
    ('scanpy', 'tl.leiden'): 'resolution',
    ('episcanpy', 'tl.leiden'): 'resolution',
    ('episcanpy', 'tl.louvain'): 'resolution',
    ('episcanpy', 'tl.kmeans'): 'num_clusters',
    ('episcanpy', 'tl.hc'): 'num_clusters',
}
TARGET_PARAMETERS = {**ELIGIBLE, ('scanpy', 'tl.louvain'): 'resolution'}
SEED = 0
MAX_SAMPLE = 2000


def selection_contract(package, function):
    target = TARGET_PARAMETERS.get((package, function))
    if target is None:
        return {}
    selection = {'target_count': dict(parameter=target, method='binary_search' if target == 'resolution' else 'direct')}
    operand = ELIGIBLE.get((package, function))
    if operand is not None:
        selection['asw'] = {'parameter': operand,
            'input': 'obsm.X_pca' if operand == 'num_clusters' else 'exact_graph_representation',
            'overridden_by': ('explicit_parameter', 'native_defaults'),
            'if_unavailable': 'ask_required_value' if operand == 'num_clusters' else 'implicit_native_default_only'}
    return selection


def candidates(parameter, n_cells):
    return ([0.1, 0.25, 0.5, 1.0, 1.5, 2.0] if parameter == 'resolution'
            else [k for k in (2, 3, 4, 6, 8, 10) if k < n_cells])


def array_sha(value):
    """Hash exact numeric storage without densifying a sparse matrix."""
    import numpy as np
    from scipy import sparse
    h = hashlib.sha256()
    h.update(str(value.shape).encode())
    if sparse.issparse(value):
        h.update(value.format.encode())
        parts = (value.indptr, value.indices, value.data)
    else:
        parts = (np.asarray(value),)
    for part in parts:
        h.update(str(part.dtype).encode())
        # nditer avoids a second complete dense representation for strided views.
        for block in np.nditer(part, flags=['external_loop', 'buffered', 'zerosize_ok'],
                               op_flags=['readonly'], order='C', buffersize=65536):
            h.update(block.tobytes())
    return h.hexdigest()


class RequiredClusterCount(ValueError):
    """ASW completed without a recommendation and the native count is required."""
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__('ASW unavailable and ' + evidence['function'] + ' requires explicit num_clusters')


class ExplicitASWUnavailable(ValueError):
    def __init__(self, evidence):
        self.evidence=evidence
        super().__init__('Requested ASW did not select a value: '+evidence['reason'])


class ASWReason(str):
    def __new__(cls, kind, message):
        reason=super().__new__(cls,message)
        reason.kind=kind
        return reason


def cells_sha(a):
    return hashlib.sha256(json.dumps(a.obs_names.tolist(), ensure_ascii=False).encode()).hexdigest()


def representation(a, record):
    key = record['representation']
    values = a.X if key == 'X' and record.get('representation_slot')!='obsm.X' else a.obsm[key]
    dims = record['dimensions']
    values = values[:, dims] if dims is not None else values
    if record.get('execution_dtype'):
        values = values.astype(record['execution_dtype'], copy=False)
    return values


def scanpy_graph_slot(neighbors, role, metadata):
    return role if neighbors in (None,'neighbors') else metadata[role+'_key']


def label_layout(paths, ids, args):
    """Use an existing layout, a graph or an unambiguous embedding on the selected cells."""
    import anndata as ad
    from anndata.io import read_elem
    from contextlib import ExitStack
    from .cell_result import analytical_representations
    import h5py
    import pandas as pd
    from .categorical import is_label_table, layout_slots, layout_values, matching_positions, selected_observations
    from .peak_h5ad import scientific_properties

    slot, graph, key = (args.get(k) for k in ('umap_slot', 'neighbors_key', 'use_rep'))
    with ExitStack() as files:
        neighborhoods, candidates = [], []
        for path in dict.fromkeys(paths):
            if is_label_table(path):
                continue
            handle = files.enter_context(h5py.File(path))
            same = path == args['input_path'] and not args.get('query_role')
            axis = ids if same else selected_observations(handle, ()).index
            try:
                positions = None if same else matching_positions(ids, axis, source='UMAP')
            except ValueError:
                continue
            if slot or not (key or graph):
                choices = [slot] if slot else layout_slots(handle)
                if len(choices) > 1:
                    return
                if choices:
                    try:
                        xy = layout_values(handle, choices[0], len(axis))
                        return xy if same else xy[positions], path, dict(slot=choices[0])
                    except (ValueError, KeyError, OSError):
                        pass
            if slot or args.get('coordinates_path'):
                continue
            for g in layout_graphs(handle, graph, key):
                neighborhoods.append((path, handle, axis, positions, g, key))
            if not graph and not neighborhoods:
                props = scientific_properties(handle, ['representations'])
                reps = analytical_representations(props)
                candidates.extend((path, handle, axis, positions, None, rep) for rep in reps if not key or key == rep)
        choices = neighborhoods or candidates
        if len(choices) != 1:
            return
        path, handle, axis, positions, graph, key = choices[0]
        view = ad.AnnData(obs=pd.DataFrame(index=axis))
        if graph:
            key = load_graph(handle, view, graph, key).get('use_rep')
        else:
            view.obsm[key] = read_elem(handle['obsm'][key])
        seed = args.get('umap_seed', 0)
        xy = umap_layout(view, key, seed)
        return xy if positions is None else xy[positions], path, dict(
            slot='X_umap', seed=seed, neighbors_key=graph, use_rep=key)


def layout_graphs(handle, graph, key):
    from .peak_h5ad import inspect, metadata_item, scientific_properties
    import h5py
    from anndata.io import read_elem
    uns = metadata_item(handle, 'uns')
    if uns is None:
        return []
    names = [graph] if graph else [g for g in uns if g == 'neighbors' or
            isinstance(metadata_item(handle, 'uns/' + g), h5py.Group) and 'connectivities_key' in uns[g]]
    checks = {g: 'graph.scanpy_connectivities.' + g for g in names}
    props = scientific_properties(handle, checks.values()) if checks else {}
    graphs = [g for g, prop in checks.items() if props.get(prop)]
    if not key or graph:
        return graphs
    paths = {g: f'uns/{g}/params/use_rep' for g in graphs if metadata_item(handle, f'uns/{g}/params/use_rep') is not None}
    if paths:
        inspect(handle, require_matrix=False, metadata_paths=tuple(paths.values()))
    return [g for g, path in paths.items() if read_elem(handle[path]) == key]


def load_graph(handle, view, graph, key):
    from anndata.io import read_elem
    from .peak_h5ad import inspect
    if '/' in graph:
        raise ValueError('Select an exact graph slot.')
    inspect(handle, require_matrix=False, metadata_paths=('uns/' + graph,), storage_only=True)
    record = read_elem(handle['uns'][graph])
    params = record['params']
    if key and params.get('use_rep') != key:
        raise ValueError('The selected neighborhood uses a different representation.')
    adjacency = scanpy_graph_slot(graph, 'connectivities', record)
    if '/' in adjacency:
        raise ValueError('Invalid Scanpy adjacency slot.')
    inspect(handle, require_matrix=False, metadata_paths=('obsp/' + adjacency,), storage_only=True)
    view.obsp['connectivities'] = read_elem(handle['obsp'][adjacency])
    view.uns['neighbors'] = dict(connectivities_key='connectivities', params=params)
    return params


def umap_layout(view, key, seed, neighbors=15):
    import scanpy as sc
    if 'neighbors' not in view.uns:
        sc.pp.neighbors(view, n_neighbors=min(neighbors, view.n_obs - 1), use_rep=key, random_state=seed)
    # A graph suffices for random initialization. Scanpy otherwise looks up
    # the original representation for spectral initialization of components.
    params = view.uns['neighbors']['params']
    init = 'spectral'
    if params.get('use_rep') not in view.obsm:
        params.pop('use_rep', None)
        init = 'random'
    sc.tl.umap(view, random_state=seed, init_pos=init)
    return view.obsm['X_umap']


def matching_graphs(package, slot, records):
    writers=('snapatac2.pp.knn',) if package=='snapatac2' else ('scanpy.pp.neighbors','episcanpy.pp.neighbors')
    return [record for record in records if record.get('graph')==slot and record.get('function') in writers]


def graph_record(a, package, name, kwargs):
    """Describe the representation actually used by the installed graph builder."""
    if package == 'snapatac2' and name == 'pp.knn':
        if kwargs.get('inplace', True) is False:
            return None
        key, dims = kwargs.get('use_rep', 'X_spectral'), kwargs.get('use_dims')
        if isinstance(dims, int):
            dims = list(range(a.obsm[key].shape[1]))[:dims]
        record = dict(graph='distances', representation=key, representation_slot='obsm.'+key, dimensions=dims,
                      metric='euclidean', metric_kwds={})
        if kwargs.get('method') == 'hora':
            record['execution_dtype'] = 'float32'
    elif package in ('scanpy', 'episcanpy') and name == 'pp.neighbors':
        from scanpy import settings
        key, n_pcs = kwargs.get('use_rep'), kwargs.get('n_pcs')
        # Mirrors the installed selector, after the native call has produced any
        # native implicit PCA. This never computes a representation a second time.
        if key is None and n_pcs!=0:
            key='X' if a.n_vars<=settings.N_PCS else 'X_pca'
            uses_obsm=key!='X'
        else:
            key=key or 'X'
            uses_obsm=key in a.obsm
        dims = list(range(a.obsm[key].shape[1]))[:n_pcs] if uses_obsm and n_pcs is not None else None
        neighbors = kwargs.get('key_added') or 'neighbors'
        record = dict(graph=a.uns[neighbors]['connectivities_key'], neighbors_key=neighbors,
                      representation=key, representation_slot='obsm.'+key if uses_obsm else 'X',
                      dimensions=dims, metric=kwargs.get('metric', 'euclidean'),
                      metric_kwds=dict(kwargs.get('metric_kwds', {})))
        effective = a.uns[neighbors].get('params', {})
        record['n_neighbors'] = int(effective['n_neighbors'])
        record['random_state'] = kwargs.get('random_state', 0)
        record['method'] = effective.get('method', kwargs.get('method', 'umap'))
        distance_slot=a.uns[neighbors]['distances_key']
        record.update(distance_slot=distance_slot,distance_sha256=array_sha(a.obsp[distance_slot]))
    else:
        return None
    record.update(function=package + '.' + name, cells_sha256=cells_sha(a),
                  graph_sha256=array_sha(a.obsp[record['graph']]),
                  representation_sha256=array_sha(representation(a, record)))
    return record


def representative_root(adata, neighbors, field, group):
    """Select the first observation at minimum distance from the group centroid."""
    import numpy as np
    from scipy import sparse
    from scanpy import settings
    from scanpy.tools._utils import _choose_representation

    metadata = adata.uns[neighbors or 'neighbors']
    if 'params' not in metadata:
        raise ValueError('The graph has no recorded analytical representation. Supply an exact starting observation.')
    params = metadata['params']
    rep = params.get('use_rep')
    n_pcs = params.get('n_pcs')
    if rep is None and n_pcs != 0 and adata.n_vars > settings.N_PCS and 'X_pca' not in adata.obsm:
        raise ValueError('The graph’s analytical representation is unavailable. Supply an exact starting observation.')
    values = _choose_representation(adata, use_rep=rep, n_pcs=n_pcs, silent=True)
    if values is None:
        raise ValueError('The graph’s analytical representation is unavailable. Supply an exact starting observation.')
    if rep is None:
        rep = 'X' if values is adata.X else 'X_pca'
    positions = np.flatnonzero(adata.obs[field].astype('string').eq(group).fillna(False).to_numpy(dtype=bool))
    if not len(positions) or not adata.obs_names.is_unique:
        raise ValueError('Select an observed population on a uniquely named cell axis.')
    selected = values[positions]
    centroid = np.asarray(selected.astype(np.float64, copy=False).mean(axis=0)).ravel()
    if sparse.issparse(selected):
        # Preserve the same float64 subtraction, norm and first-minimum
        # tie break, with only one dense feature row live at a time.
        selected = selected.tocsr()
        distances = np.empty(len(positions))
        for index in range(len(positions)):
            distances[index] = np.linalg.norm(selected[index:index+1].toarray() - centroid, axis=1)[0]
    else:
        distances = np.linalg.norm(np.asarray(selected, dtype=np.float64) - centroid, axis=1)
    if not np.isfinite(distances).all():
        raise ValueError('The trajectory graph representation has non-finite values in the starting population.')
    closest = int(distances.argmin())
    return dict(method='nearest_euclidean_to_arithmetic_centroid', population=group, grouping_field=field,
        representation=rep, n_dimensions=int(selected.shape[1]), population_size=int(len(positions)),
        observation_id=str(adata.obs_names[positions[closest]]), distance=float(distances[closest]),
        neighbors_key=neighbors or 'neighbors', tie_break='first in source cell order')


def diffusion_graph(a, neighbors_key):
    from scanpy._utils import NeighborsView
    from scipy import sparse

    view = NeighborsView(a, neighbors_key)
    graph = view['connectivities']
    return dict(neighbors_key=neighbors_key or 'neighbors', cells_sha256=cells_sha(a),
                connectivities_sha256=array_sha(graph.tocsr() if sparse.issparse(graph) else graph))

def valid_graphs(a, records, *, require_representation=True):
    cells = cells_sha(a) if records else None
    retained = []
    for record in records:
        try:
            if (record['cells_sha256'] == cells and record['graph_sha256'] == array_sha(a.obsp[record['graph']])
                    and (not require_representation or representation_matches(a, record))):
                retained.append(record)
        except KeyError:
            continue
    return retained


def representation_matches(a, record):
    try:
        return record['representation_sha256'] == array_sha(representation(a, record))
    except KeyError:
        return False


def evaluation_record(a, package, name, kwargs, graphs):
    """No inferred representation, graph conversion, or visualization substitute."""
    if name in ('tl.kmeans', 'tl.hc'):
        record = dict(representation='X_pca', dimensions=None, metric='euclidean', metric_kwds={},
                      graph=None, cells_sha256=cells_sha(a))
        record['representation_sha256'] = array_sha(a.obsm['X_pca'])
    else:
        if kwargs.get('restrict_to') is not None:
            return None, ASWReason('inapplicable','Restricted clustering is not adapted for ASW selection.')
        if name == 'tl.louvain' and kwargs.get('flavor', 'vtraag') != 'vtraag':
            return None, ASWReason('inapplicable','ASW resolution selection requires the native resolution-aware vtraag flavor.')
        if package == 'snapatac2':
            key = 'distances'
        else:
            neighbors = kwargs.get('neighbors_key') or 'neighbors'
            try:
                key = kwargs.get('obsp') or scanpy_graph_slot(neighbors,'connectivities',a.uns.get(neighbors, {}))
            except KeyError:
                key=None
        matches=matching_graphs(package,key,graphs)
        if len(matches) != 1:
            return None, ASWReason('missing_prerequisite','No exact accepted graph/representation association is available.')
        record = matches[0]
    if record['representation'] == 'X_umap' or record.get('visualization'):
        return record, ASWReason('inapplicable','Visualization coordinates are not an ASW clustering representation.')
    return record, None


def invoke(function, a, package, name, kwargs, policy, graphs, *, require_asw=False, parameter_origin=None, target_arguments=None, retained_candidate=None):
    """Return the native result and evidence; retain winning labels without replay."""
    if policy == 'target_count':
        try:
            from .target_cluster_count import invoke as invoke_target_count
        except ImportError:  # Isolated native matrix worker.
            from target_cluster_count import invoke as invoke_target_count
        parameter = TARGET_PARAMETERS[(package, name)]
        return invoke_target_count(function, a, package, name, kwargs, parameter, target_arguments, graphs,
                                   retained=retained_candidate)
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from sklearn.metrics import silhouette_score
    try:
        from .cell_result import grouping_key
    except ImportError:  # Isolated worker imports repository-controlled siblings.
        from cell_result import grouping_key
    parameter = ELIGIBLE.get((package, name))
    if parameter is None:
        return function(a, **kwargs), None
    default = inspect.signature(function).parameters[parameter].default
    evidence = dict(package=package, function=package + '.' + name, parameter=parameter,
                    origin=(parameter_origin or 'explicit') if parameter in kwargs else 'native_default',
                    selected_value=kwargs.get(parameter, None if default is inspect.Parameter.empty else default),
                    candidates=[], sample_count=0, evaluation_seed=SEED,
                    cells_sha256=cells_sha(a), criterion='sklearn.metrics.silhouette_score',
                    tie_rule='first candidate in ascending order', status='not_requested')
    evidence['strategy_intent']='explicit_native_defaults' if policy=='native_defaults' else (
        'explicit_asw' if require_asw else 'implicit_asw' if policy=='asw' else 'none')
    if parameter in kwargs or policy != 'asw':
        result = function(a, **kwargs)
        record, reason = evaluation_record(a, package, name, kwargs, graphs)
        evidence['input'] = record
        if reason:
            evidence['input_unavailable_reason'] = reason
        return result, evidence
    record, unavailable = evaluation_record(a, package, name, kwargs, graphs)
    evidence['input'] = record
    if unavailable is None:
        values = representation(a, record)
        if record['metric'] == 'precomputed' and sparse.issparse(values):
            unavailable = ASWReason('missing_prerequisite','Sparse precomputed input does not establish complete pairwise distances for ASW.')
    if unavailable is None:
        sample = np.sort(np.random.default_rng(SEED).choice(a.n_obs, min(MAX_SAMPLE, a.n_obs), replace=False))
        evidence.update(sample_count=len(sample), sample_positions_sha256=array_sha(sample))
        sampled = values[sample]
        if record['metric'] == 'precomputed':
            sampled = sampled[:, sample]
        numeric = sampled.data if sparse.issparse(sampled) else sampled
        if not np.isfinite(numeric).all() or sampled.shape[1] == 0:
            unavailable = ASWReason('missing_prerequisite','ASW representation is empty or nonfinite.')
    key = grouping_key(package, name, kwargs)
    best = fallback = None
    before_obs = a.obs[key].copy() if key in a.obs else None
    uns_key = name.split('.')[1]
    before_uns = deepcopy(a.uns.get(uns_key))
    def restore():
        if before_obs is None:
            if key in a.obs:
                a.obs.pop(key)
        else:
            a.obs[key] = before_obs.copy()
        if before_uns is None:
            a.uns.pop(uns_key, None)
        else:
            a.uns[uns_key] = deepcopy(before_uns)
    if unavailable is None:
        for value in candidates(parameter, a.n_obs):
            restore()
            # Every native call has the same input population, graph and kwargs;
            # only this one candidate parameter changes. Native errors propagate.
            result = function(a, **dict(kwargs, **{parameter: value}))
            target = result if isinstance(result, ad.AnnData) else a
            independent = result is not None and not isinstance(result, ad.AnnData)
            labels = np.asarray(result if independent else target.obs[key])
            selected = labels[sample]
            count = len(np.unique(selected))
            score, reason = None, None
            if pd.isna(selected).any() or np.any(selected.astype(str) == '-1'):
                reason = 'Missing or unassigned native labels in the fixed evaluation sample.'
            elif not 2 <= count < len(sample):
                reason = 'ASW requires 2 <= number of labels < evaluation sample size.'
            else:
                try:
                    score = float(silhouette_score(sampled, selected, metric=record['metric'], **record['metric_kwds']))
                except ValueError as exc:
                    reason = 'Undefined ASW: ' + str(exc)
                if score is not None and not np.isfinite(score):
                    score, reason = None, 'Native representation produced a nonfinite silhouette.'
            evidence['candidates'].append(dict(value=value, asw=score, n_labels=count, undefined_reason=reason))
            # Keep only native-written grouping data (and native params), avoiding
            # a full count/graph copy for every candidate or replay of the winner.
            improved = score is not None and (best is None or score > best[1])
            if not improved and value != default:
                continue
            snapshot = (value, score, result.copy() if independent else target.obs[key].copy(),
                        deepcopy(target.uns.get(uns_key)), independent)
            if value == default:
                fallback = snapshot
            if improved:
                best = snapshot
    restore()
    winner = best or fallback
    if best is not None:
        evidence.update(origin='automatic', status='selected', selected_value=best[0])
    else:
        evidence.update(status='unavailable', reason=unavailable or 'No candidate has a defined ASW.',
                        unavailable_kind=unavailable.kind if unavailable else 'undefined_scores')
        if default is inspect.Parameter.empty:
            if package == 'episcanpy' and name in ('tl.kmeans', 'tl.hc') and parameter == 'num_clusters':
                raise RequiredClusterCount(evidence)
            raise ValueError('ASW unavailable and ' + package + '.' + name + ' requires explicit ' + parameter)
        if require_asw:
            raise ExplicitASWUnavailable(evidence)
    if winner is None:
        return function(a, **kwargs), evidence
    kwargs[parameter] = winner[0]
    if winner[4]:
        return winner[2], evidence
    target = a.copy() if kwargs.get('copy', False) else a
    target.obs[key] = winner[2]
    if winner[3] is not None:
        target.uns[uns_key] = winner[3]
    return (target if kwargs.get('copy', False) else None), evidence
