"""Production deterministic iterative annotation coordinator.

Native science belongs to registered ICTA-1 children. Re-entering this function
reconstructs the tree from their accepted outcomes; no branch database is needed.
"""
from collections import deque
from threading import Lock
from time import perf_counter, process_time

from agent.orchestration.annotation_runs import annotation_invocation
from agent.orchestration.verification_authority import accepted_authorities
from agent.schemas.prior_output import PriorOutputRef
from agent.schemas.verification_authority import AuthorityError, digest
from agent.tools._file_identity import file_closure
from .cell_result import describe
from .local_subdivision import (_read, _metadata, projected_membership, sibling_comparisons,
                                subdivision_outcome, LOCAL_METHODS)
from . import unified_annotation as identity
from .native_gene_activity import corresponding_positions
from .sequence_prediction import library

CHILDREN = frozenset({'run_snapatac2'})
DEFAULT_MAXIMUM_LEVELS = 3


def branch_id(parent, group):
    return 'branch-' + digest(dict(parent=parent, native_group=group))


def groups(native, binding):
    if binding is None:
        obs, = _metadata({'matrix_path': native['source']['path']}, 'obs')
        column = native['groupby']
        if column not in obs or obs[column].isna().any():
            raise ValueError('The selected original group column must assign every observation')
        return column, obs, list(dict.fromkeys(obs[column].tolist()))
    descriptor = describe(binding.tool_name, native)
    if not descriptor or not descriptor['grouping']:
        raise ValueError('An accepted native clustering is required; initial planning owns its prerequisites')
    obs, = _metadata(native, 'obs')
    column = descriptor['grouping']
    if obs[column].isna().any():
        raise ValueError('Native grouping has missing labels without explicit population identity')
    # First appearance on the accepted scientific cell axis, never display sorting.
    return column, obs, list(dict.fromkeys(obs[column].tolist()))


def coordinate(arguments, execution_identity):
    """Durable hook for the single production annotation ToolSpec."""
    from . import hierarchical_annotation as publication
    args = publication.arguments(arguments)
    inv = annotation_invocation()
    readers = inv.evidence_context()
    maximum = args.get('maximum_levels', DEFAULT_MAXIMUM_LEVELS)
    if type(maximum) is not int or maximum < 1:
        raise ValueError('maximum_levels is a positive analysis budget, including initial level 1')
    local_kwargs = args.get('local_kwargs', {})
    if set(local_kwargs) - {m.removeprefix('snapatac2.') for m in LOCAL_METHODS}:
        raise ValueError('Only the approved native local methods can be configured')
    from agent.tools.data.authority_context import current
    source = (current().files if current() is not None else file_closure)([args['input_path']])[0]
    if args.get('input_sha256', source['sha256']) != source['sha256']:
        raise AuthorityError('Original annotation source changed')
    if 'group_column' in args:
        from .cell_result import unresolved_input
        if unresolved_input(current(), source['path'], args['group_column']):
            raise ValueError('Select a retained clustering candidate or a matched clustering assignment before annotation.')
        if 'grouping_path' in args:
            raise ValueError('Select the original source column or an accepted native grouping, not both')
        grouping = None
        initial = dict(origin='user_supplied', source=source, groupby=args['group_column'],
            qualification='Intended grouping role supplied by researcher; biological identity and derivation not validated.')
        groupby, original_obs, initial_groups = groups(initial, grouping)
        positions = list(range(len(original_obs)))
    else:
        grouping = inv.input_binding('grouping_path')
        _, initial = _read(grouping, **readers)
        groupby, original_obs, initial_groups = groups(initial, grouping)
        with accepted_authorities(readers['store'], grouping.run_id) as context:
            positions = corresponding_positions(source['path'], source['sha256'],
                initial['matrix_path'], initial['matrix_sha256'], context)
        source_obs, = _metadata({'matrix_path': source['path']}, 'obs')
        if positions != list(range(len(original_obs))) or len(source_obs) != len(positions):
            raise AuthorityError('Initial grouping must retain every original ordered cell exactly once')
    lib = library()
    entry = identity.installed(lib, args.get('marker_reference_id'), use_default=False)
    started, cpu = perf_counter(), process_time()
    resource = lib.check(entry)
    database = resource['database']
    from agent.tools._file_identity import snapshots, unchanged
    before = snapshots(r['path'] for r in entry['files'])
    tissue = args.get('tissue') or identity.ALL
    reference = identity.load_reference(database['path'], args['species'], tissue,
        approved_hgnc=resource['approved_hgnc']['path'])
    unchanged(before)
    operations, annotations, subdivisions = [], {}, {}
    overrides = args.get('operation_overrides', {})
    applied = set()
    scheduling_lock = Lock()
    def progress(**details):
        if hasattr(inv, 'progress'):
            inv.progress(**details)

    progress(reference_seconds=perf_counter()-started, reference_cpu_seconds=process_time()-cpu)

    def overridden(branch, operation, native_args):
        for key, override in overrides.items():
            if (override['branch_id'], override['operation_id']) != (branch, operation):
                continue
            if override['tool_name'] != 'run_snapatac2' or override['function_name'] != native_args['function_name']:
                raise AuthorityError('Edited branch operation changed its native function')
            changes = override['arguments']
            if set(changes) - {'kwargs','count_slot','parameter_selection'}:
                raise ValueError('Only native parameters of the captured operation can be edited')
            native_args = dict(native_args)
            for name, value in changes.items():
                native_args[name] = dict(native_args.get(name,{}), **value) if name=='kwargs' else value
            if 'parameter_selection' in changes:
                native_args['require_asw']=changes['parameter_selection']=='asw'
            applied.add(key)
        return native_args

    def invoke(branch, operation, native_args, parent_inputs=None):
        tool = 'run_snapatac2'
        package = tool.removeprefix('run_')
        methods = [package + '.' + row['function_name']
                   for row in (native_args, *native_args.get('continuous_operations', ()))]
        progress(branch_id=branch, operation_id=operation, function_name=methods[0],
                 scientific_functions=methods)
        invoked = perf_counter()
        child = inv.invoke(branch_id=branch, operation_id=operation, tool_name=tool,
                           arguments=native_args, parent_inputs=parent_inputs)
        completed = perf_counter()
        binding = inv.output(branch, operation, 'matrix' if native_args.get('local_peaks') else 'dataset')
        from agent.schemas.orchestration import _serialize
        native = _serialize(child.steps[0].result)
        progress(branch_id=branch, operation_id=operation,
                 child_invocation_seconds=completed-invoked,
                 accepted_result_read_seconds=perf_counter()-completed)
        operations.append(dict(branch_id=branch, operation_id=operation,
            binding=binding.to_dict(), native_result=native))
        return binding, native

    if 'activity_path' in args:
        activity = inv.input_binding('activity_path')
        _, activity_result = _read(activity, **readers)
        description = activity_result['parameters'].get('gene_activity', {})
        if description.get('construction', {}).get('method') == 'episcanpy.tl.geneactivity' or not description:
            raise ValueError('Select suitable SnapATAC2 or declared existing Gene Activity')
    else:
        activity_source = inv.input_binding('activity_source_path') if 'activity_source_path' in args else None
        function = 'pp.make_gene_matrix'
        kwargs = dict(counting_strategy='paired-insertion', include_gene_body=True,
                      upstream=2000, downstream=0, id_type='gene')
        kwargs.update(args.get('activity_kwargs', {}))
        if 'use_x' not in kwargs:
            from .peak_h5ad import scientific_properties
            path = source['path'] if activity_source is None else _read(activity_source, **readers)[1]['matrix_path']
            fragments = scientific_properties(path, ('fragment_storage',))['fragment_storage']
            if not fragments and activity_source is None and grouping is not None:
                fragments = scientific_properties(initial['matrix_path'], ('fragment_storage',))['fragment_storage']
                if fragments:
                    activity_source = grouping
            kwargs.setdefault('use_x', not fragments)
        activity, activity_result = invoke('initial', 'activity',
            overridden('initial', 'activity', dict(
                **({'input_path': PriorOutputRef(activity_source, 'matrix_path')} if activity_source is not None else {}),
                function_name=function, kwargs=kwargs)),
            parent_inputs={**{key: key for key in ('gene_anno_path', 'gene_anno_sha256') if key in args},
                           **({'input_path': 'input_path'} if activity_source is None else {})})

    started = perf_counter()
    from agent.orchestration.prior_outputs import merge_context
    parent_context = current()
    with accepted_authorities(readers['store'], activity.run_id) as context:
        if parent_context is not None:
            merge_context(context, parent_context)
        activity_positions = corresponding_positions(source['path'], source['sha256'],
            activity_result['matrix_path'], activity_result['matrix_sha256'], context)
    if activity_positions != positions:
        raise AuthorityError('Annotation requires the entire original ordered population')
    construction = activity_result['parameters']['gene_activity']['construction']
    gene_annotation = None
    if construction.get('method') == 'snapatac2.pp.make_gene_matrix':
        from .sequence_prediction import read
        manifest = read(activity_result['manifest_path'], activity_result['manifest_sha256'])
        gene_annotation = manifest['arguments'].get('gene_anno_path')
    scores = identity.DatasetScores(activity_result['matrix_path'], original_obs.index, reference,
                                    gene_annotation=gene_annotation, progress=progress)
    del reference

    def annotate(round_id, column, populations):
        started, cpu = perf_counter(), process_time()
        rows = {}
        for label, members in populations.items():
            inv.check_cancelled()
            rows[label] = scores.group(label, column, members)
            rows[label]['member_sha256'] = digest(original_obs.index[members].tolist())
        annotations[round_id] = dict(schema=identity.EVIDENCE, clusters=list(rows.values()))
        progress(branch_id=round_id, group_scoring_and_d3_seconds=perf_counter()-started,
                 group_scoring_and_d3_cpu_seconds=process_time()-cpu)
        return rows

    initial_populations = {g: [] for g in initial_groups}
    for i, group in enumerate(original_obs[groupby]):
        initial_populations[group].append(i)
    initial_annotation = annotate('initial', groupby, {g:p for g,p in initial_populations.items() if g!='-1'})
    annotations['initial']['projection'] = scores.projection
    branches, queue = [], deque()

    def add(parent, label, depth, positions, binding, annotation, round_id, peak_slot='X'):
        annotation = None if annotation is None else identity.branch_annotation(annotation)
        reportable = identity.reportable_identity(annotation)
        row = dict(branch_id=branch_id(parent, label), parent=parent, cluster=label, level=depth,
            positions=positions, n_cells=len(positions), residual_positions=list(positions),
            reportable=reportable, annotation=annotation, annotation_round=round_id, stopping_reason=None,
            grouping_binding=None if binding is None else binding.to_dict())
        branches.append(row)
        queue.append((row, peak_slot))
        return row

    for label in initial_groups:
        add(None, label, 1, initial_populations[label],
            grouping, initial_annotation.get(label), 'initial')
    from .peak_h5ad import has_region_matrix
    peak_path = source['path'] if grouping is None else initial['matrix_path']
    can_refine = maximum > 1 and has_region_matrix(peak_path)
    use_original_peaks = (maximum > 1 and not can_refine and grouping is not None
                          and has_region_matrix(source['path']))
    def process_branch(item):
        inv.check_cancelled()
        branch, inherited_slot = item
        additions = []
        with scheduling_lock:
            pending.remove(branch['branch_id'])
            progress(level=branch['level'], branch_id=branch['branch_id'], pending_branches=len(pending), outcome=None)
        if branch['cluster'] == '-1':
            branch['stopping_reason'] = 'native_unassigned'
            progress(outcome=branch['stopping_reason'], function_name=None, operation_id=None)
            return additions
        if branch['level'] >= maximum:
            branch['stopping_reason'] = 'maximum_levels'
            progress(outcome=branch['stopping_reason'], function_name=None, operation_id=None)
            return additions
        if not (can_refine or use_original_peaks):
            branch['stopping_reason'] = 'peak_space_unavailable'
            progress(outcome=branch['stopping_reason'], function_name=None, operation_id=None)
            return additions
        members = []
        for method in LOCAL_METHODS:
            function = method.removeprefix('snapatac2.')
            native_args = dict(function_name=function, kwargs=local_kwargs.get(function, {}))
            if function == 'tl.leiden':
                native_args['parameter_selection'] = args.get('parameter_selection', 'asw')
                if args.get('parameter_selection')=='asw':native_args['require_asw']=True
            members.append(overridden(branch['branch_id'], function, native_args))
        parent_positions = branch['positions']
        parent_cells = original_obs.index[parent_positions].tolist()
        peak_binding = grouping if can_refine else None
        unit_args = dict(members[0], continuous_operations=members[1:], local_peaks=True,
                         cell_subset=dict(positions=parent_positions, cell_ids=parent_cells))
        if inherited_slot != 'X' and unit_args.get('count_slot', 'X') == 'X':
            unit_args['count_slot'] = inherited_slot
        if peak_binding is not None:
            unit_args['input_path'] = PriorOutputRef(peak_binding, 'matrix_path')
        previous, local_native = invoke(branch['branch_id'], 'local_refinement', unit_args,
            parent_inputs={'input_path': 'input_path'} if peak_binding is None else None)
        selection, local_column, candidates, unassigned = projected_membership(
            local_native, parent_positions, parent_cells)
        root_positions = {g: [parent_positions[i] for i in members] for g, members in candidates.items()}
        local_annotations = annotate(branch['branch_id'], local_column, root_positions)
        children = [dict(cluster=g, local_positions=members, positions=root_positions[g],
                         annotation=local_annotations[g]) for g, members in candidates.items()]
        started, cpu = perf_counter(), process_time()
        comparisons, retained = sibling_comparisons(children, scores, inv.check_cancelled)
        progress(branch_id=branch['branch_id'], q3_seconds=perf_counter()-started, q3_cpu_seconds=process_time()-cpu)
        kept = {p for c in children if c['cluster'] in retained for p in c['positions']}
        residual = [p for p in parent_positions if p not in kept]
        outcome = subdivision_outcome(children, residual, retained)
        subdivisions[branch['branch_id']] = dict(schema='b-q3-70.v2', outcome=outcome,
            local_steps=[previous.to_dict()], parent_membership=selection,
            children=[dict(cluster=c['cluster'], local_positions=c['local_positions'],
                           retained=c['cluster'] in retained) for c in children],
            comparisons=comparisons, unassigned_local_positions=unassigned)
        branch['stopping_reason'] = outcome
        branch['residual_positions'] = residual
        progress(outcome=outcome, function_name=None, operation_id=None)
        for child in children:
            if child['cluster'] in retained:
                additions.append((branch['branch_id'], child['cluster'], branch['level'] + 1,
                    child['positions'], previous, child['annotation'], branch['branch_id'],
                    local_native.get('peak_storage_slot', 'X')))
        return additions
    while queue:
        wave = list(queue)
        pending = {row['branch_id'] for row, _ in wave}
        queue.clear()
        results = (inv.map_branches(process_branch, wave) if hasattr(inv, 'map_branches') else
                   [process_branch(item) for item in wave])
        for additions in results:
            for addition in additions:
                add(*addition)
    # Scheduling never defines scientific ordering. Each branch's dependencies
    # run in sequence; aggregate complete waves in original BFS branch order.
    order = {'initial': -1, **{b['branch_id']: i for i, b in enumerate(branches)}}
    operations.sort(key=lambda row: order[row['branch_id']])
    annotations = dict(sorted(annotations.items(), key=lambda row: order[row[0]]))
    subdivisions = dict(sorted(subdivisions.items(), key=lambda row: order[row[0]]))
    if set(overrides) != applied:
        raise ValueError('The selected edited operation was not reached in this hierarchy')
    unchanged(before)
    hierarchy = dict(schema='hierarchical-annotation.v1', completion='complete', maximum_levels=maximum,
        source=source, grouping=initial if grouping is None else grouping.to_dict(), activity=activity.to_dict(),
        input_results=([initial] if grouping is not None else []) + [activity_result],
        marker_reference=dict(id=entry['id'], version=entry['version'], database=database,
            approved_hgnc=resource['approved_hgnc'],
            schema_version=resource['schema_version'], species=args['species'], tissue=tissue,
            descriptor=entry, **({'tissue_context': args['tissue_context']} if 'tissue_context' in args else {})),
        branches=branches, operations=operations,
        interpretation=dict(method=identity.METHOD, measurement=construction,
            activity_function=activity_result['function_name'], q3_threshold=.70),
        limitations='Computational identities and within-data sibling support. Independent biological validation was not performed.')
    started = perf_counter()
    result = publication.publish(args, execution_identity, hierarchy, annotations, subdivisions,
                                 resource_files=entry['files'])
    progress(publication_seconds=perf_counter()-started, pending_branches=0, outcome='complete', function_name=None, operation_id=None)
    return result


def annotate_scATAC_cell_types(input_path, marker_reference_id, output_dir, *,
        grouping_path=None, group_column=None, input_sha256=None, activity_path=None, activity_source_path=None,
        gene_anno_path=None, gene_anno_sha256=None,
        activity_kwargs=None, maximum_levels=DEFAULT_MAXIMUM_LEVELS,
        local_kwargs=None, parameter_selection='asw', species=None,
        tissue=None, operation_overrides=None, previous_annotation_path=None, tissue_context=None, assembly=None):
    """Production execution requires the owning durable Runtime."""
    raise RuntimeError('Annotation requires its owning durable Runtime and accepted scientific inputs')
