"""Count-only parameter selection for the existing native clustering worker."""
from copy import deepcopy
import math

DEFAULTS = {'target_resolution_min': 0.0, 'target_resolution_max': 3.0, 'target_max_trials': 30}
TARGET_FIELDS = frozenset((*DEFAULTS, 'target_cluster_count', 'target_count_source', 'target_reference_field'))
CANDIDATE_SOURCE = ('target_candidate_path', 'target_candidate_sha256')
CANDIDATE_SLOT = 'agent_target_count_candidates'


def requested_policy(arguments):
    selection = arguments.get('parameter_selection')
    if selection is None and any(arguments.get(key) is not None for key in
                                 ('target_cluster_count', 'target_count_source', 'target_reference_field')):
        return 'target_count'
    return selection


def active(arguments):
    conflict = arguments.get('target_count_conflict')
    return conflict == 'target_count' or (conflict is None and requested_policy(arguments) == 'target_count')


def settings(arguments):
    values = DEFAULTS | {k: arguments[k] for k in DEFAULTS if k in arguments}
    lower, upper, trials = (values[k] for k in DEFAULTS)
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (lower, upper)) or not 0 <= lower < upper:
        raise ValueError('Target search requires finite bounds with 0 ≤ lower < upper.')
    if type(trials) is not int or trials < 1:
        raise ValueError('Maximum search trials must be a positive integer.')
    return lower, upper, trials


def population(frame, kwargs):
    restricted = kwargs.get('restrict_to')
    return frame if restricted is None else frame.loc[frame[restricted[0]].isin(restricted[1])]


def reference_count(frame, field):
    from pandas.api.types import is_numeric_dtype, is_string_dtype
    from pandas import CategoricalDtype

    if field not in frame:
        raise ValueError('The selected reference label field is absent from the clustering population.')
    series = frame[field]
    if not (isinstance(series.dtype, CategoricalDtype) or is_string_dtype(series.dtype)
            or is_numeric_dtype(series.dtype)):
        raise ValueError('Select a categorical, text or numeric reference label field.')
    labels = series.dropna()
    labels = labels[~labels.map(lambda value: isinstance(value, str) and not value.strip()).astype(bool)]
    return dict(field=field, observed_categories=int(labels.nunique()), missing_labels=len(series) - len(labels),
                population_size=len(series))


def target(frame, kwargs, arguments):
    subset = population(frame, kwargs)
    if arguments.get('target_count_source') == 'reference' or (
            arguments.get('target_count_source') is None and arguments.get('target_reference_field') is not None):
        reference = reference_count(subset, arguments.get('target_reference_field'))
        count = reference['observed_categories']
        source = dict(kind='reference', **reference)
    else:
        count = arguments.get('target_cluster_count')
        source = dict(kind='explicit', population_size=len(subset))
    if type(count) is not int or not 1 <= count <= len(subset):
        raise ValueError('Target cluster count must be a positive integer within the selected population size.')
    return count, source


def graph_identity(adata, package, kwargs, graphs):
    try:
        from .native_clustering import array_sha, cells_sha, matching_graphs, scanpy_graph_slot
    except ImportError:
        from native_clustering import array_sha, cells_sha, matching_graphs, scanpy_graph_slot

    neighbors = kwargs.get('neighbors_key') or 'neighbors'
    slot = ('distances' if package == 'snapatac2' else
            kwargs.get('obsp') or scanpy_graph_slot(neighbors, 'connectivities', adata.uns.get(neighbors, {})))
    identity = dict(graph=slot, cells_sha256=cells_sha(adata), graph_sha256=array_sha(adata.obsp[slot]))
    records = matching_graphs(package, slot, graphs)
    if len(records) == 1 and all(records[0].get(k) == v for k, v in identity.items()):
        identity.update(records[0])
    return identity


def invoke(function, adata, package, name, kwargs, parameter, arguments, graphs, *, retained=None):
    """Use the same graph and native kwargs throughout. Install a result only on exact match or acceptance."""
    import anndata as ad
    import pandas as pd
    try:
        from .cell_result import grouping_key
        from .native_clustering import cells_sha
    except ImportError:
        from cell_result import grouping_key
        from native_clustering import cells_sha

    count, source = target(adata.obs, kwargs, arguments)
    key = grouping_key(package, name, kwargs)
    uns_key = name.split('.')[1]
    before_labels = adata.obs.get(key)
    before_labels = None if before_labels is None else before_labels.copy()
    before_uns = deepcopy(adata.uns.get(uns_key))
    graph = graph_identity(adata, package, kwargs, graphs) if parameter == 'resolution' else None
    native_kwargs = deepcopy({k: v for k, v in kwargs.items() if k != parameter})
    cells = cells_sha(adata)
    # Use positions even when the dataset has duplicate observation names.
    restriction = kwargs.get('restrict_to')
    positions = slice(None) if restriction is None else adata.obs[restriction[0]].isin(restriction[1]).to_numpy()

    def restore():
        if before_labels is None:
            if key in adata.obs:
                adata.obs.pop(key)
        else:
            adata.obs[key] = before_labels.copy()
        if before_uns is None:
            adata.uns.pop(uns_key, None)
        else:
            adata.uns[uns_key] = deepcopy(before_uns)

    def trial(value):
        call = deepcopy(native_kwargs)
        call[parameter] = value
        if name == 'tl.louvain':
            # Both installed Louvain wrappers write to partition_kwargs. Keep
            # the same empty default content while giving each call its own dict.
            call['partition_kwargs'] = dict(call.get('partition_kwargs', {}))
        restore()
        result = function(adata, **call)
        output = result if isinstance(result, ad.AnnData) else adata
        independent = result is not None and not isinstance(result, ad.AnnData)
        if cells_sha(output) != cells:
            raise ValueError('Native clustering changed the ordered observation axis.')
        labels = pd.Series(result, index=adata.obs_names) if independent else output.obs[key].copy()
        selected = labels.iloc[positions] if restriction is not None else labels
        if len(selected) != source['population_size'] or selected.isna().any():
            raise ValueError('Native clustering did not return one label per selected observation.')
        unassigned = selected.astype(str) == '-1' if package == 'snapatac2' else None
        groups = selected if unassigned is None else selected[~unassigned]
        return (int(groups.nunique()), 0 if unassigned is None else int(unassigned.sum()), labels,
                deepcopy(output.uns.get(uns_key)), independent, result)

    evidence = dict(package=package, function=package + '.' + name, parameter=parameter,
                    strategy='target_count', strategy_intent='target_count', origin='target_count',
                    target_count=count, target_source=source, actual_count=None, selected_value=None,
                    matched=False, trial_count=0, candidates=[], cells_sha256=cells,
                    input=graph, native_kwargs=native_kwargs)
    if parameter == 'num_clusters':
        actual, unassigned, _, _, _, result = trial(count)
        kwargs[parameter] = count
        evidence.update(status='selected' if actual == count else 'unmatched', search_method='direct_native_count',
                        actual_count=actual, selected_value=count, matched=actual == count, unassigned_cells=unassigned)
        return result, evidence

    lower, upper, budget = settings(arguments)
    evidence.update(search_method='binary_search', settings=dict(lower=lower, upper=upper, max_trials=budget))
    if retained is not None:
        frame, prior, chosen = retained
        for field in ('function', 'target_count', 'target_source', 'native_kwargs', 'cells_sha256', 'settings'):
            if prior.get(field) != evidence[field]:
                raise ValueError('Retained candidate differs from the selected search inputs.')
        if prior['input']['graph_sha256'] != graph['graph_sha256'] or cells_sha(frame) != cells:
            raise ValueError('Retained candidate graph or ordered observation axis differs.')
        row = next((row for row in prior['nearest'] if row['trial'] == chosen), None)
        if row is None:
            raise ValueError('Select an offered trial from the accepted unmatched search.')
        snapshot = frame.uns[CANDIDATE_SLOT][str(chosen)]
        kwargs[parameter] = row['value']
        if snapshot['independent']:
            result = snapshot['labels']
        else:
            output = adata.copy() if native_kwargs.get('copy') else adata
            output.obs[key] = frame.obs[row['label_field']].copy()
            if 'native_uns' in snapshot:
                output.uns[uns_key] = snapshot['native_uns']
            else:
                output.uns.pop(uns_key, None)
            result = output if native_kwargs.get('copy') else None
        evidence.update(prior, status='candidate_accepted', selected_value=row['value'],
                        actual_count=row['n_labels'], unassigned_cells=row['unassigned_cells'], accepted_trial=chosen, trials_reused=True)
        return result, evidence

    closest = {}
    for index in range(budget):
        value = lower + (upper - lower) / 2
        if not lower < value < upper:  # The interval reached floating-point precision.
            break
        actual, unassigned, labels, native_uns, independent, result = trial(value)
        row = dict(trial=index + 1, value=value, n_labels=actual, unassigned_cells=unassigned)
        evidence['candidates'].append(row)
        evidence['trial_count'] += 1
        if actual == count:
            output = result if isinstance(result, ad.AnnData) else adata
            if graph_identity(output, package, kwargs, graphs) != graph:
                raise ValueError('Native clustering changed the selected graph.')
            kwargs[parameter] = value
            evidence.update(status='selected', actual_count=actual, selected_value=value, matched=True, unassigned_cells=unassigned)
            return result, evidence
        side = 'below' if actual < count else 'above'
        if side not in closest or abs(actual - count) < abs(closest[side][0]['n_labels'] - count):
            closest[side] = (row, labels, native_uns, independent)
        if side == 'below':
            lower = value
        else:
            upper = value

    restore()
    # Keep only the nearest observed assignment on each side, with the complete
    # trial history. No assignment receives the primary native grouping slot.
    snapshots = {}
    nearest = []
    for side in ('below', 'above'):
        if side not in closest:
            continue
        row, labels, native_uns, independent = closest[side]
        row = dict(row, side=side)
        snapshot = dict(independent=independent)
        if native_uns is not None:
            snapshot['native_uns'] = native_uns
        if independent:
            snapshot['labels'] = labels.to_numpy()
        else:
            slot = '_agent_target_count_trial_' + str(row['trial'])
            while slot in adata.obs:
                slot += '_'
            adata.obs[slot] = labels
            row['label_field'] = slot
        nearest.append(row)
        snapshots[str(row['trial'])] = snapshot
    if snapshots:
        adata.uns[CANDIDATE_SLOT] = snapshots
    evidence.update(status='unmatched', nearest=nearest)
    if graph_identity(adata, package, kwargs, graphs) != graph:
        raise ValueError('Native clustering changed the selected graph.')
    return None, evidence


def validate_policy(package, function, arguments, parameter):
    kwargs = arguments.get('kwargs', {})
    if not active(arguments):
        return
    if parameter is None:
        raise ValueError('Target cluster count applies only to adapted native clustering functions.')
    if function == 'tl.louvain' and kwargs.get('flavor', 'vtraag') != 'vtraag':
        raise ValueError('The installed Louvain search uses the resolution-aware vtraag flavor.')
    if parameter == 'resolution':
        settings(arguments)
    elif any(key in arguments for key in DEFAULTS):
        raise ValueError('This native function takes num_clusters directly. Resolution search settings do not apply.')


def prepare(package, function, arguments, context, parameter):
    """Resolve reference selection on the observable source through canonical Preparation."""
    from dataclasses import replace
    import re

    import h5py
    from agent.schemas import StepOutputRef
    from agent.orchestration.scientific_inputs import (
        ScientificDiagnostic, ScientificInputRequired, parameter_requirements,
    )
    from agent.tools._file_identity import checked_file
    from . import categorical

    policy = requested_policy(arguments)
    supplied = any(key in arguments for key in TARGET_FIELDS)
    conflict = arguments.get('target_count_conflict')
    kwargs = arguments.get('kwargs', {})
    if (supplied and policy in ('asw', 'native_defaults') or
            policy == 'target_count' and parameter in kwargs) and conflict is None:
        req, = parameter_requirements(context.tool, ('target_count_conflict',))
        raise ScientificInputRequired(replace(req, messages=(
            'Select the target cluster count strategy or keep the requested native parameter settings.',)),
            bindings=arguments)
    if policy != 'target_count' and conflict != 'target_count':
        return arguments
    if conflict == 'explicit':
        return arguments
    arguments = dict(arguments)
    arguments.setdefault('parameter_selection', 'target_count')
    try:
        validate_policy(package, function, arguments, parameter)
        mode = arguments.get('target_count_source')
        field = arguments.get('target_reference_field')
        count = arguments.get('target_cluster_count')
        if mode is None and field is not None and count is not None:
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('target_count_source',)), bindings=arguments)
        reference = mode == 'reference' or mode is None and field is not None
        if not reference and count is None:
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('target_cluster_count',)), bindings=arguments)
        if not reference and (type(count) is not int or count < 1):
            raise ValueError('Target cluster count must be a positive integer.')

        value = arguments.get('input_path')
        seen = set()
        # These registered preparation steps preserve observation metadata.
        while isinstance(value, StepOutputRef) and value.step_id not in seen:
            seen.add(value.step_id)
            _, upstream = context.selected.get(value.step_id, (None, {}))
            if upstream.get('function_name') not in ('pp.neighbors', 'pp.knn', 'pp.pca', 'tl.pca', 'tl.spectral', 'pp.lsi') or (
                    upstream.get('cell_subset') is not None or upstream.get('input_orientation') == 'features_by_cells'):
                break
            value = upstream.get('input_path')
        source = context.existing(value)
        inspect_labels = (reference and source is not None and arguments.get('input_orientation') != 'features_by_cells'
                          and arguments.get('cell_subset') is None)
        if inspect_labels:
            available = categorical.fields(checked_file(source.path, source.sha256))
            plausible = [name for name in available if not name.startswith('_agent_') and
                         re.search(r'cell.?type|subtype|subclass|annotat|label|cell.?identit|cell.?class|细胞类型|細胞類型', name, re.I)]
            with h5py.File(source.path, 'r') as handle:
                declared = handle['obs'].attrs.get('column-order', ())
                fields = [field] if field is not None and field in declared else plausible or available
                read_fields = list(fields)
                if restriction := kwargs.get('restrict_to'):
                    read_fields.append(restriction[0])
                frame = population(categorical.selected_observations(handle, read_fields), kwargs)
            records = {name: reference_count(frame, name) for name in fields}
            checked_file(source.path, source.sha256)
            viable = [name for name, record in records.items() if record['observed_categories']]
            if field in viable or (field is None and len(viable) == 1 and viable[0] in plausible):
                return dict(arguments, target_reference_field=viable[0])
        else:
            viable, records = [], {}
        if reference and (field is None or inspect_labels):
            req, = parameter_requirements(context.tool, ('target_reference_field',))
            raise ScientificInputRequired(replace(req, choices=tuple(viable),
                applicability=dict(req.applicability, target_reference_counts=records),
                messages=('Select the reference label field whose observed categories determine the target cluster count.',)),
                bindings=arguments)
        return arguments
    except ScientificInputRequired:
        raise
    except (ValueError, KeyError) as exc:
        raise ScientificDiagnostic('NATIVE_TARGET_COUNT_INVALID', str(exc)) from exc
