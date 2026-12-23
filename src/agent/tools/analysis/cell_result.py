"""Transient cell-artifact capabilities, derived from accepted owner metadata.

Callers authenticate publication/acceptance first. A file's field names alone
never grant these capabilities. No catalog, authority or scientific work lives here.
"""
from collections.abc import Mapping

DEDICATED = ('project_response_umap','annotate_scATAC_cell_types','predict_cell_types','impute_accessibility')
NATIVE = ('run_snapatac2', 'run_scanpy', 'run_episcanpy')
TOOLS = DEDICATED + NATIVE
_PRESERVE = frozenset(('pp.select_features', 'tl.spectral', 'pp.knn',
                      'tl.leiden', 'tl.louvain', 'tl.kmeans', 'tl.hc', 'tl.dbscan',
                      'tl.umap', 'tl.tsne', 'pp.pca', 'tl.pca', 'pp.neighbors',
                      'tl.diffmap', 'tl.dpt', 'tl.paga', 'pl.paga'))


def layout_method(slot):
    for key, method in (('X_umap', 'UMAP'), ('X_tsne', 't-SNE')):
        if slot == key or slot.startswith(key + '_') or slot.endswith(key[1:]):
            return method


def analytical_representations(properties):
    roles = properties.get('representation_slots', {})
    candidates = tuple(
        key for key in properties.get('representations', ())
        if roles.get(key) == 'analytical' or (not layout_method(key) and key != 'spatial' and not key.endswith('_class_probabilities')
            and not key.startswith('X_draw_graph_') and roles.get(key) != 'visualization')
    )
    documented = tuple(key for key in candidates if roles.get(key) == 'analytical')
    return documented or candidates


def grouping_key(package, function, kwargs):
    """Installed native grouping slots, including Scanpy's restricted suffix."""
    supported = {'snapatac2': ('tl.leiden', 'tl.dbscan'),
                 'scanpy': ('tl.leiden', 'tl.louvain'),
                 'episcanpy': ('tl.leiden', 'tl.louvain', 'tl.kmeans', 'tl.hc')}
    if function not in supported.get(package, ()):
        return None
    default = function.split('.')[1]
    key = kwargs.get('key_added', default)
    if package != 'snapatac2' and kwargs.get('restrict_to') is not None and key == default:
        key += '_R'
    return key


def unresolved_grouping(tool, result):
    """The written grouping slot remains unavailable after an unmatched search."""
    if tool not in NATIVE:
        return None
    parameters = result.get('parameters', {})
    selection = parameters.get('parameter_selection', {})
    if (selection.get('strategy'), selection.get('parameter'), selection.get('status')) != (
            'target_count', 'resolution', 'unmatched'):
        return None
    package, _, function = result.get('function_name', '').partition('.')
    return grouping_key(package, function, parameters.get('kwargs', {}))


def unresolved_input(context, path, field):
    """Check a named observation operand against verified native ancestry."""
    if context is None:
        return False
    from pathlib import Path
    sources = {}
    selected = None
    for proof in context.proofs.values():
        for tool in NATIVE:
            if proof.kind != 'native_' + tool.removeprefix('run_') + '_matrix':
                continue
            result = proof.result_metadata
            if not result.get('matrix_sha256'):
                continue
            sources[result['matrix_sha256']] = (tool, result)
            if Path(result['matrix_path']) == Path(path):
                selected = result['matrix_sha256']
    seen = set()
    while selected in sources and selected not in seen:
        seen.add(selected)
        tool, result = sources[selected]
        if unresolved_grouping(tool, result) == field:
            return True
        descriptor = describe(tool, result)
        if not descriptor or not descriptor['preserves_cell_identity'] or descriptor['grouping'] == field:
            break
        selected = result['source_identity']['sha256']
    return False


def representation_key(package, function, kwargs):
    """Written native representation names shared by promises and publication."""
    if kwargs.get('inplace',True) is False:
        return None
    if function in ('pp.pca','tl.pca'):return 'X_pca'
    if function=='tl.spectral':return 'X_spectral'
    if function=='tl.diffmap':return 'X_diffmap'
    if function=='tl.tsne':return 'X_tsne'
    if function in ('pp.lsi','RunSVD'):return 'X_lsi'
    if function=='tl.umap':return 'X_'+(kwargs.get('key_added') or 'umap') if package=='snapatac2' else 'X_umap'
    if function=='pp.mnc_correct':return kwargs.get('key_added') or kwargs.get('use_rep','X_spectral')+'_mnn'
    return None


_TRANSFORM_MEASUREMENTS = {'pp.binarize':'native_binarized_supplied_measurement',
    'BinarizeCounts':'native_binarized_supplied_measurement','pp.log1p':'log1p_transformed_measurement',
    'pp.scale':'scanpy_scaled_measurement','RunTFIDF':'Signac_TFIDF'}


def count_measurement(measurement):
    if measurement in ('peak_counts','fragment_counts','insertion_counts','paired_insertion_counts',
                       'binary_accessibility','native_binarized_supplied_measurement'):
        return True
    if (measurement in _TRANSFORM_MEASUREMENTS.values() or measurement.endswith('_library_size_normalized')
            or measurement in ('osp_predicted_tfidf','imputed_tfidf','episcanpy_tfidf','chromVAR_bias_corrected_deviations')):
        return False
    return None


def matrix_transform(package, function, kwargs):
    measurement = (package+'_library_size_normalized' if function=='pp.normalize_total'
                   else _TRANSFORM_MEASUREMENTS.get(function))
    if measurement is None or kwargs.get('inplace',True) is False:
        return None, None
    target = 'layers.'+kwargs['layer'] if kwargs.get('layer') else 'obsm.'+kwargs['obsm'] if kwargs.get('obsm') else 'X'
    return target, measurement


def describe(tool, result):
    """Describe actual produced slots; retained fields are not new computations."""
    if tool not in TOOLS:
        return None
    if tool == 'project_response_umap':
        return dict(path_field='analysis_path', sha_field='analysis_sha256', coordinates='X_umap',
                    coordinate_method='tl.umap', grouping=None, preserves_counts=False,
                    preserves_cell_identity=False, input_argument='input_path')
    if tool in ('predict_cell_types','impute_accessibility'):
        return dict(path_field='analysis_path', sha_field='analysis_sha256', coordinates=None,
                    grouping=None, preserves_counts=tool=='predict_cell_types',
                    preserves_cell_identity=True, input_argument='input_path')
    if tool == 'annotate_scATAC_cell_types':
        return dict(path_field='annotated_h5ad_path', sha_field='annotated_h5ad_sha256',
                    coordinates=None, grouping=None, preserves_counts=True,
                    preserves_cell_identity=True, input_argument='input_path')
    package = tool.removeprefix('run_')
    if result.get('contract_version') != 'native-' + package + '-matrix.v1' or not result.get('matrix_path'):
        return None
    if operations := result.get('scientific_operations'):
        retained = set(result['result_slots'])
        views = [describe(tool, dict(member, contract_version=result['contract_version'],
                                    matrix_path=result['matrix_path'],
                                    result_slots=retained.intersection(member['result_slots']))) for member in operations]
        grouping = next((view['grouping'] for view in reversed(views) if view['grouping']), None)
        coordinate = next((view for view in reversed(views) if view['coordinates']), {})
        return dict(views[-1], grouping=grouping, coordinates=coordinate.get('coordinates'),
                    coordinate_method=coordinate.get('coordinate_method'),
                    preserves_counts=all(view['preserves_counts'] for view in views),
                    preserves_cell_identity=all(view['preserves_cell_identity'] for view in views))
    full = result.get('function_name', '')
    if not full.startswith(package + '.'):
        return None
    function = full[len(package)+1:]
    parameters = result.get('parameters', {})
    kwargs = parameters.get('kwargs', {})
    slots = result.get('result_slots', ())
    if not isinstance(kwargs, Mapping):
        return None
    # Independent native returns have their own slots; inherited H5AD fields
    # cannot be offered as newly computed UMAP/clustering.
    inplace = kwargs.get('inplace', True) is not False
    coordinate = representation_key(package, function, kwargs) if function in ('tl.umap', 'tl.tsne') else None
    coordinates = coordinate if coordinate and 'obsm.' + coordinate in slots else None
    grouping = grouping_key(package, function, kwargs)
    same_cells = parameters.get('input_orientation') != 'features_by_cells' and parameters.get('cell_subset') is None
    return dict(path_field='matrix_path', sha_field='matrix_sha256',
        coordinates=coordinates, coordinate_method=function if coordinates else None,
        grouping=grouping if inplace and grouping and 'obs.' + grouping in slots else None,
        preserves_counts=same_cells and function in _PRESERVE and parameters.get('count_slot', 'X') == 'X',
        preserves_cell_identity=(function in _PRESERVE or
            package=='episcanpy' and function in ('pp.tfidf','pp.lsi'))
            and same_cells,
        input_argument='input_path')


def unit_input_step(step_id, argument, planned, results):
    """Locate the actual published or external operand of a verified matrix unit."""
    from agent.schemas import StepOutputRef

    step = planned[step_id]
    while isinstance(ref := step.arguments.get(argument), StepOutputRef):
        previous = results[ref.step_id]
        if not previous.result or previous.result.get('execution_unit') != step_id:
            break
        step = planned[ref.step_id]
    return step


def file(tool, result):
    descriptor = describe(tool, result)
    if descriptor is None:
        return None
    return dict(path=result[descriptor['path_field']], sha256=result[descriptor['sha_field']])


def planned_coordinates(tool, arguments, *, include_tsne=False):
    """Selection offer only; actual written slots are checked after acceptance."""
    return tool == 'project_response_umap' or (tool in NATIVE
        and arguments.get('function_name') in (('tl.umap', 'tl.tsne') if include_tsne else ('tl.umap',))
        and arguments.get('kwargs', {}).get('inplace', True) is not False)


def planned_count_preservation(tool, arguments):
    return (tool in NATIVE and arguments.get('function_name') in _PRESERVE
            and arguments.get('count_slot', 'X') == 'X')


def native_coordinate_source(context, path, sha):
    """Exact accepted native written-slot projection, never H5AD-name inference."""
    if context is None:
        return None
    context.validate_anchors()
    for proof in context.proofs.values():
        for tool in NATIVE:
            if proof.kind != 'native_' + tool.removeprefix('run_') + '_matrix':
                continue
            result = proof.result_metadata
            if result.get('matrix_sha256') != sha or str(result.get('matrix_path')) != str(path):
                continue
            descriptor = describe(tool, result)
            if (descriptor is None or descriptor.get('coordinate_method') != 'tl.umap'
                    or not descriptor['coordinates'] or not descriptor['preserves_counts']):
                raise ValueError('Selected native publication has no qualified written UMAP coordinates')
            return dict(field=descriptor['coordinates'], source_sha256=result['source_identity']['sha256'])
    return None


def native_group_rows(context, path, sha, source_sha, cell_ids):
    """Consume verified native groups in the existing invocation authority DAG.

    Return None only when this is not a native publication in that DAG. A loose
    file, inherited field or independent return cannot acquire native authority.
    """
    if context is None:
        return None
    context.validate_anchors()
    rows = {}
    for proof in context.proofs.values():
        for tool in NATIVE:
            if proof.kind == 'native_' + tool.removeprefix('run_') + '_matrix':
                result = proof.result_metadata
                descriptor = describe(tool, result)
                if descriptor is not None:
                    rows[result['matrix_sha256']] = (tool, result, descriptor)
    selected = rows.get(sha)
    if selected is None:
        return None
    if str(selected[1]['matrix_path']) != str(path):
        raise ValueError('Selected native grouping locator differs from its verified publication.')
    def lineage(identity):
        found, seen = [], set()
        while identity in rows:
            if identity in seen:
                raise ValueError('Cyclic native scientific dependency.')
            seen.add(identity)
            tool, result, descriptor = rows[identity]
            found.append((tool, result, descriptor))
            if not descriptor['preserves_counts']:
                return identity, found
            identity = result['source_identity']['sha256']
        return identity, found
    root, ancestors = lineage(sha)
    if root != lineage(source_sha)[0]:
        raise ValueError('Clustering must retain the exact original count-file identity')
    groups = None
    for tool, result, descriptor in ancestors:
        if unresolved_grouping(tool, result):
            break
        if descriptor['grouping']:
            groups = (result, descriptor)
            break
    if groups is None:
        raise ValueError('Selected native publication has no verified written clustering slot.')
    from .categorical import observations, require_same_cells
    result, descriptor = groups
    ids, labels = observations(result['matrix_path'], result['matrix_sha256'], descriptor['grouping'])
    require_same_cells(tuple(map(str, cell_ids)), ids)
    if labels.isna().any():
        raise ValueError('Selected grouping contains missing labels.')
    context.validate_anchors()
    return list(zip(ids, map(str, labels)))


def source_bound_cluster_rows(cell_ids, analysis_path, analysis_sha256, source_sha256):
    """Project accepted native labels only for the exact source and ordered cells."""
    from agent.tools.data.authority_context import current
    rows = native_group_rows(current(), analysis_path, analysis_sha256, source_sha256, cell_ids)
    if rows is None:
        raise ValueError('Grouping requires an accepted native clustering of the exact source')
    return rows
