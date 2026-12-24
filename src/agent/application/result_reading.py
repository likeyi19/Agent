"""Resolve categorical reads through accepted outputs and recorded dependencies.

Identity and access live here; observation decoding and statistics live with the
scientific owner. Optional figure delivery uses the existing composer and pins.
"""
from agent.schemas import StepOutputRef, PriorOutputRef
from agent.orchestration.prior_outputs import accepted_step_digest, validated_output
from agent.orchestration.verification_authority import _accepted_step

from agent.tools._file_identity import snapshots
from agent.tools.analysis.cell_result import TOOLS, describe, file as result_file, unit_input_step, unresolved_grouping


EVALUATIONS = ('evaluate_cell_clustering', 'evaluate_cell_predictions', 'evaluate_reference_integration')
CATEGORICAL_TOOLS = (*TOOLS, *EVALUATIONS, 'extract_cell_embeddings', 'subset_cells', 'inspect_scATAC', 'summarize_cell_observations', 'split_cells')

def _input_step(state, stored, planned, argument):
    if not stored.result.get('scientific_operations'):
        return planned
    return unit_input_step(planned.step_id, argument, {step.step_id: step for step in state.plan.steps},
                           {result.step_id: result for result in state.steps})


def dependency(store, run_id, step_id, argument):
    stored, planned, current = _accepted_step(store, run_id, step_id)
    parent, _, run = _dependency(store, current, stored, _input_step(current, stored, planned, argument), argument)
    return run.run_id, parent.step_id


def _dependency(store, current, stored, planned, argument, registry=None):
    ref = planned.arguments.get(argument)
    if isinstance(ref, StepOutputRef):
        if ref.step_id not in planned.depends_on:
            raise ValueError('Scientific dependency is not declared.')
        accepted = _accepted_step(store, current.run_id, ref.step_id, state=current)
    elif isinstance(ref, PriorOutputRef):
        accepted, _ = validated_output(ref.binding, store=store, registry=registry, output_key=ref.output_key)
    else:
        raise ValueError('Reading requires recorded scientific source lineage.')
    if accepted[0].result[ref.output_key] != stored.resolved_arguments[argument]:
        raise ValueError('Accepted scientific dependency changed.')
    return accepted


def _lineages(store, accepted, *, counts=True, cells=True, registry=None):
    """Follow the common input once. Each axis ends at its own transformation."""
    count_path, cell_path, seen = [], [], set()
    while counts or cells:
        stored, planned, state = accepted
        key = state.run_id, stored.step_id
        if key in seen:
            raise ValueError('Cyclic accepted scientific lineage.')
        seen.add(key)
        descriptor = describe(stored.tool_name, stored.result)
        if counts:
            count_path.append(accepted)
        if cells and (descriptor or not cell_path):
            cell_path.append(accepted)
        if not descriptor:
            break
        counts = counts and descriptor['preserves_counts']
        cells = cells and descriptor['preserves_cell_identity']
        if not counts and not cells:
            break
        if stored.tool_name.startswith('run_'):
            sha = stored.result['source_identity']['sha256']
            if sha != stored.resolved_arguments.get('input_sha256', sha):
                raise ValueError('Accepted native input digest changed.')
        argument = descriptor['input_argument']
        entry = _input_step(state, stored, planned, argument)
        if not isinstance(entry.arguments.get(argument), (StepOutputRef, PriorOutputRef)):
            break
        accepted = _dependency(store, state, stored, entry, argument, registry)
        if accepted[0].tool_name == 'inspect_scATAC':
            break  # Inspection passes through the supplied file.
    return count_path, cell_path


def analysis_lineage(store, run_id, step_id, *, cell_axis=False, state=None):
    """The recorded cell-analysis chain, shared by source and method readers."""
    accepted = _accepted_step(store, run_id, step_id, state=state)
    counts, cells = _lineages(store, accepted, counts=not cell_axis, cells=cell_axis)
    return tuple((run.run_id, step, plan) for step, plan, run in (cells if cell_axis else counts))


def observation_choices(store, registry, run_id, step_id, *, lineage=None):
    """Recorded observation operands along the exact accepted cell lineage."""
    from .structured_parameters import operation_arguments
    choices, seen = [], set()
    for source_run, step, _ in lineage or analysis_lineage(store, run_id, step_id, cell_axis=True):
        tool = registry.get(step.tool_name)
        arguments = operation_arguments(step)
        for name, spec in (*tool.required_arguments.items(), *tool.optional_arguments.items()):
            semantics = spec.planning
            value = arguments.get(name)
            if (semantics and semantics.observation_source and isinstance(value, str)
                    and semantics.observation_axis == 'obs' and len(value) <= 256):
                identity = tool.name, name, value, semantics.provenance_role
                if identity in seen:
                    continue
                seen.add(identity)
                choices.append(dict(tool=tool.name, argument=name, field=value,
                    role=semantics.provenance_role, run_id=source_run, step_id=step.step_id))
    return choices


def observation_input(store, registry, choice, *, axis):
    '''Locate the exact source of a recorded observation argument.'''
    from .structured_parameters import operation_arguments

    stored, planned, state = _accepted_step(store, choice['run_id'], choice['step_id'])
    if stored.tool_name != choice['tool']:
        return None
    tool = registry.get(stored.tool_name)
    name = choice['argument']
    spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
    plan = None if spec is None else spec.planning
    args = operation_arguments(stored)
    if (plan is None or plan.observation_source is None or plan.observation_axis != axis
            or plan.provenance_role != choice['role'] or args.get(name) != choice['field']):
        return None
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == plan.observation_source)
    source = port.members[0].field_name
    path = args.get(source)
    if not path:
        return None
    proof = stored.verification.artifact_authority or {}
    sha = next((pin['sha256'] for pin in proof.get('historical_sources', ()) if pin['path'] == path), None)
    if sha is None:
        sha = next((args.get(m.field_name) for m in port.members if m.name in ('sha256', 'manifest_sha256')), None)
    previous = _input_step(state, stored, planned, source).arguments.get(source)
    return str(path), sha, previous.binding if isinstance(previous, PriorOutputRef) else None


def accepted_parent_source(store, registry, source):
    """The exact input of a producer that declares a dataset lineage port."""
    from agent.orchestration.prior_outputs import source_port

    binding = source.binding
    producer = source_port(registry, binding.tool_name, binding.source_port)
    if not producer.lineage_from_port:
        return None
    semantic = registry.get(binding.tool_name).semantic_planning
    port = next(p for p in semantic.consumer_ports if p.name == producer.lineage_from_port)
    (stored, _, _), authority = validated_output(binding, store=store, registry=registry)
    path = stored.resolved_arguments.get(port.members[0].field_name)
    return next((pin for pin in authority.record['historical_sources'] if pin['path'] == path), None)


def original_source(store, run_id, step_id, *, cell_axis=False, state=None):
    """Follow only exact accepted source identities."""
    accepted = _accepted_step(store, run_id, step_id, state=state)
    counts, cells = _lineages(store, accepted, counts=not cell_axis, cells=cell_axis)
    return _source(store, (cells if cell_axis else counts)[-1], cell_axis)


def _source(store, accepted, cell_axis, registry=None):
    from agent.orchestration.verification_authority import _step_authority
    stored, planned, run = accepted
    if stored.tool_name in ('predict_cell_types','impute_accessibility','extract_cell_embeddings'):
        from agent.tools.analysis.cell_representation import OWNERS
        manifest, _ = OWNERS[stored.tool_name].load(stored.result['manifest_path'], stored.result['manifest_sha256'])
        if stored.tool_name == 'impute_accessibility' and not cell_axis:
            return None
        path = manifest['arguments']['input_path']
        pin = next(f for f in manifest['sources'] if f['path'] == path)
        return dict(path=path, sha256=pin['sha256'])
    if stored.tool_name == 'annotate_scATAC_cell_types':
        if stored.resolved_arguments.get('input_path'):
            return dict(path=stored.resolved_arguments['input_path'],
                        sha256=stored.resolved_arguments.get('input_sha256') or _annotation_source_sha(stored))
        return None
    descriptor = describe(stored.tool_name, stored.result)
    if descriptor and stored.tool_name.startswith('run_'):
        _step_authority(store, stored, planned, run, registry)
        if descriptor['preserves_cell_identity' if cell_axis else 'preserves_counts']:
            identity = stored.result['source_identity']
            if identity['sha256'] != stored.resolved_arguments.get('input_sha256', identity['sha256']):
                raise ValueError('Native source identity changed.')
            return dict(path=stored.resolved_arguments['input_path'], sha256=identity['sha256'])
        return result_file(stored.tool_name, stored.result)
    if stored.result.get('matrix_path') and stored.result.get('matrix_sha256'):
        _step_authority(store, stored, planned, run, registry)
        return dict(path=stored.result['matrix_path'], sha256=stored.result['matrix_sha256'])
    return None


def evaluation_data(step):
    """The selected step owns the files, regardless of which output named it."""
    from pathlib import Path
    if step.tool_name == 'evaluate_cell_clustering':
        result = step.result
        return ({'layout.h5ad': dict(path=result['layout_path'], sha256=result['layout_sha256'])}
                if result.get('layout_path') else {})
    record = step.verification.artifact_authority
    return {Path(pin['path']).name: pin for pin in record['files']} if record else {}


def evaluation_layout(step):
    data = evaluation_data(step)
    return next((data[k] for k in ('layout.h5ad', 'states.h5ad', 'comparison.h5ad') if k in data), None)


def evaluation_views(step, files=None):
    """The numerical operands for each available view, in plotting order."""
    tool = step.tool_name
    if tool == 'evaluate_cell_clustering':
        return {'clustering-metrics': ()}
    if tool not in (*EVALUATIONS, 'evaluate_regulatory_predictions', 'evaluate_ccre_knockout'):
        return {}
    if files is None:
        files = evaluation_data(step)
    if not files:
        return {}
    manifest = step.verification.artifact_authority['resources']['manifest_identity']
    metrics = ('metrics.json',)
    if tool == 'evaluate_reference_integration':
        return {'rdi-metrics': metrics} if manifest.get('has_scores', True) else {}
    if tool == 'evaluate_regulatory_predictions':
        return {'regulatory': () if 'metrics.json' in files else ('epizoo-metrics.json', 'matched-accessibility.tsv')}
    if tool == 'evaluate_ccre_knockout':
        return {'distances': metrics} if manifest['provenance'].get('comparable_populations') else {}
    from agent.tools.analysis.prediction_evaluation import CLASSIFICATION_TABLES, CORRELATION_TITLES, PT_FIGURES
    tables = {*CLASSIFICATION_TABLES, 'probability.tsv', 'signal-distributions.tsv',
              *(key.replace('_', '-') + '.tsv' for key in CORRELATION_TITLES)}
    views = {name[:-4].removesuffix('-counts'): (name,) for name in files
             if name.removeprefix('standardized-') in tables}
    if 'sankey.json' in files:
        views['sankey'] = ('sankey.json',)
        if step.result['evaluation'] == 'classification':
            views['composition'] = views['sankey']
    if 'means.tsv.gz' in files:
        views['response-signal'] = metrics + ('means.tsv.gz',)
    if 'changes.tsv.gz' in files:
        views['response-signal'] = views['response-change'] = metrics + ('changes.tsv.gz',)
        views['response-overview'] = views['response-change'] + ('largest-changes.tsv',)
    if 'pt-da.tsv.gz' in files:
        for name in PT_FIGURES:
            views[name[:-4]] = metrics + (('pt-da.tsv.gz',) if name in ('pt-means.png', 'pt-changes.png') else ())
    if 'osp-means.tsv.gz' in files:
        fits = metrics + ('osp-means.tsv.gz',) + (('da_ccres.tsv.gz',) if 'da_ccres.tsv.gz' in files else ())
        views['osp-fitting'] = views['osp-change-fitting'] = fits
    if manifest.get('has_direction'):
        views['osp-direction'] = metrics
    return views


def evaluation_plots(sessions, selected, views, confusion_input=None):
    """Read each selected product once and pin only operands used by each figure."""
    from agent.tools._file_identity import checked_file
    from agent.tools.analysis.sequence_prediction import read
    from agent.tools.models.scientific_figures import evaluation_figure, table_figure, read_plot_table
    from agent.report.visualization import evaluation_projection

    if 'registered_source' in selected:
        from agent.tools.analysis.categorical import is_label_table
        file = _registered_file(sessions, selected['registered_source'])
        path, sha = file['path'], file['sha256']
        if not is_label_table(path):
            raise ValueError('Select a delimited numerical table.')
        before = snapshots([path])
        table = read_plot_table(checked_file(path, sha))
        ref = dict(selected, artifact_kind='evaluation', artifact_path=path, field='table',
                   integrity=dict(sha256=sha), role='evaluation')
        return tuple(evaluation_projection(
            view, table_figure(view, table, supplied=True, confusion_input=confusion_input), [ref]
        ) for view in views), before

    store = sessions._application.run_store
    step, _, run = _accepted_step(store, selected['run_id'], selected['step_id'])
    if accepted_step_digest(step) != selected['accepted_step_sha256']:
        raise ValueError('Changed accepted evaluation.')
    source = dict(accepted_output=selected, tool_name=step.tool_name, producing_step_id=step.step_id)
    if step.tool_name != 'evaluate_cell_clustering':
        from agent.orchestration.verification_authority import _accepted
        _accepted(store, run.run_id, step.step_id, state=run, registry=sessions._application.registry)
    args = step.resolved_arguments
    files = evaluation_data(step)
    inputs = evaluation_views(step, files)
    names = dict.fromkeys(name for view in views for name in inputs[view])
    before = snapshots(files[k]['path'] for k in names)
    data, sources = {}, {}
    for name in names:
        pin = files[name]
        path, sha = pin['path'], pin['sha256']
        sources[name] = dict(source, artifact_kind='evaluation', artifact_path=path, field=name,
                             integrity=dict(sha256=sha), role='evaluation')
        if name.endswith('.json'):
            data[name] = read(path, sha)
        elif name in ('changes.tsv.gz', 'means.tsv.gz'):
            from agent.tools.models.response_summary import read_means
            data[name] = read_means(checked_file(path, sha), data['metrics.json'], views)
        else:
            data[name] = read_plot_table(checked_file(path, sha), name)
    projections = []
    for view in views:
        keys = inputs[view]
        if keys:
            refs = [sources[k] for k in keys]
            values = (data[k] for k in keys)
        else:
            refs = [dict(source, role='evaluation', artifact_kind='evaluation',
                         integrity=dict(sha256=selected['accepted_step_sha256']))]
            values = (step.result,)
        figure = evaluation_figure(view.removeprefix('standardized-'), *values, args=args)
        projections.append(evaluation_projection(view, figure, refs))
    return tuple(projections), before


def handoff(store, run_id, step_id, *, include_inherited_coordinates=False, accepted=None, lineages=None, registry=None):
    """Transient accepted cell result, with produced slots and count ancestry.

    Each ancestor is an accepted execution. No fields are discovered to grant
    scientific capability, and no upstream algorithm or publication is replayed.
    """
    from agent.orchestration.verification_authority import _step_authority
    accepted = accepted or _accepted_step(store, run_id, step_id)
    stored, planned, run = accepted
    if stored.tool_name in EVALUATIONS:
        file = evaluation_layout(stored)
        if not file:
            return None
        if stored.tool_name != 'evaluate_cell_clustering':
            _step_authority(store, stored, planned, run, registry)
        return dict(file=file, coordinates=None,
                    groups=None, source=None, path_field='layout_path' if stored.tool_name == 'evaluate_cell_clustering'
                    else 'manifest_path', preserves_counts=False, preserves_cell_identity=False)
    descriptor = describe(stored.tool_name, stored.result)
    if descriptor is None:
        return None
    if stored.tool_name.startswith('run_'):
        _, authority, _, _ = _step_authority(store, stored, planned, run, registry)
        if authority.record['resources']['result_metadata'] != stored.result:
            raise ValueError('Accepted native result metadata changed.')
    counts, cells = lineages or _lineages(store, accepted, registry=registry,
        cells=include_inherited_coordinates or descriptor['coordinates'] is not None)
    grouping = None
    for parent, plan, state in counts:
        if unresolved_grouping(parent.tool_name, parent.result):
            break
        item = describe(parent.tool_name, parent.result)
        if item and item['grouping']:
            if parent is not stored and parent.tool_name.startswith('run_'):
                _step_authority(store, parent, plan, state, registry)
            grouping = dict(run_id=state.run_id, step_id=parent.step_id,
                accepted_step_sha256=accepted_step_digest(parent), field=item['grouping'],
                **result_file(parent.tool_name, parent.result))
            break
    coordinate_origin = None
    if include_inherited_coordinates and descriptor['coordinates'] is None and descriptor['preserves_cell_identity']:
        from agent.tools.analysis.peak_h5ad import scientific_properties
        written = set(stored.result.get('result_slots', ()))
        file = result_file(stored.tool_name, stored.result)
        for parent, plan, state in cells[1:]:
            parent_descriptor = describe(parent.tool_name, parent.result)
            slot = parent_descriptor.get('coordinates') if parent_descriptor else None
            if slot:
                key = 'obsm.' + slot
                if key not in written and scientific_properties(file['path'], (key,)).get(key):
                    _step_authority(store, parent, plan, state, registry)
                    descriptor = dict(descriptor, coordinates=slot,
                                      coordinate_method=parent_descriptor['coordinate_method'])
                    coordinate_origin = dict(run_id=state.run_id, step_id=parent.step_id)
                    break
            written.update(parent.result.get('result_slots', ()))
    source = _source(store, counts[-1], False, registry)
    cell_source = None
    if descriptor['coordinates']:
        terminal = cells[-1][0]
        view = describe(terminal.tool_name, terminal.result)
        if counts[-1] is cells[-1] and view['preserves_counts'] == view['preserves_cell_identity']:
            cell_source = source
        else:
            cell_source = _source(store, cells[-1], True, registry)
    return dict(**descriptor, file=result_file(stored.tool_name, stored.result), source=source, groups=grouping,
        cell_source=cell_source,
        **({'coordinate_origin': coordinate_origin} if coordinate_origin else {}))


def _files(sessions, run, step, output_key=None):
    result = step.result
    files = {}
    if step.tool_name in EVALUATIONS:
        file = evaluation_layout(step)
        return {'result': dict(file, role='evaluation_observation')} if file else {}
    if step.tool_name == 'inspect_scATAC' and result.get('source_sha256'):
        files['source'] = dict(path=result['input_path'], sha256=result['source_sha256'],
                               role='supplied_source_observation; biological validity not assessed')
    elif step.tool_name == 'split_cells':
        spec = sessions._application.registry.get(step.tool_name)
        for _, port in spec.collection_members(result):
            path, sha = (member.field_name for member in port.members)
            if path == output_key:
                files['result'] = dict(path=result[path], sha256=result[sha], role='retained_observation')
                break
    elif step.tool_name == 'summarize_cell_observations':
        files['source'] = dict(path=step.resolved_arguments['input_path'], sha256=result['source_identity']['sha256'],
                               role='supplied_source_observation; biological validity not assessed')
    elif step.tool_name == 'extract_cell_embeddings':
        files['result'] = dict(path=result['analysis_path'], sha256=result['analysis_sha256'],
                               role='copied_supplied_source_observation; biological validity not assessed')
    elif step.tool_name == 'annotate_scATAC_cell_types':
        files['result'] = dict(path=result['annotated_h5ad_path'], sha256=result['annotated_h5ad_sha256'],
            role='accepted_result_observation')
    elif result_file(step.tool_name, result) is not None:
        files['result'] = dict(**result_file(step.tool_name, result), role='computational_assignment')
    try:
        original = original_source(sessions._application.run_store, run.run_id, step.step_id, state=run)
    except (ValueError, OSError, KeyError):
        original = None  # Missing lineage limits association, not independent facts.
    if original is not None:
        files['source'] = dict(original, role='supplied_source_observation; biological validity not assessed')
    return files


def _role(step, location, name, file, *, classifier_fields=None):
    if location == 'result' and step.tool_name in ('predict_cell_types','impute_accessibility'):
        method = step.resolved_arguments['method']
        if step.tool_name == 'predict_cell_types':
            from agent.tools.analysis.categorical import annotation_fields, classifier_label_fields
            if classifier_fields is None:
                classifier_fields = annotation_fields(file['path'], (name,))
            if name in classifier_fields or name in {
                    f'{method}_{role}_index' for role in classifier_label_fields(method).values()}:
                return 'computational_assignment'
        return 'copied_supplied_source_observation; biological validity not assessed'
    if location == 'result' and step.tool_name == 'annotate_scATAC_cell_types':
        from agent.tools.analysis.hierarchical_annotation import annotation_column
        return 'computational_assignment' if annotation_column(name) else 'copied_supplied_source_observation; biological validity not assessed'
    if location == 'result' and step.tool_name.startswith('run_'):
        descriptor = describe(step.tool_name, step.result)
        return ('computational_assignment' if descriptor and name == descriptor['grouping']
                else 'retained_observation; not a newly produced assignment')
    return file['role']


def inventory(sessions, run, step, *, offset=0, limit=32, field=None, include_numeric=False, output_key=None):
    from agent.tools.analysis.categorical import annotation_fields, fields
    if step.tool_name not in CATEGORICAL_TOOLS:
        return dict(fields=[], complete=True)
    from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value
    entries, unavailable = [], []
    previous = None
    for location, file in _files(sessions, run, step, output_key).items():
        # Metadata discovery is shallow. Selected reading checks the exact bytes.
        try:
            identity = file['path'], file['sha256']
            if previous != identity:
                names = fields(file['path'], include_numeric=include_numeric)
                previous = identity
            classifier_fields = (annotation_fields(file['path'], names)
                                 if location == 'result' and step.tool_name == 'predict_cell_types' else None)
        except (ValueError, OSError, KeyError):
            unavailable.append(location)
            continue
        for name in names:
            if _unsafe_fact_field(name) or _unsafe_fact_value(name):
                unavailable.append(location)
                continue
            handle = location + ':' + name
            if field is None or field == handle:
                entries.append(dict(field=handle, label=name,
                                    role=_role(step, location, name, file, classifier_fields=classifier_fields)))
    page = entries[offset:offset+limit]
    return dict(fields=page, total_fields=len(entries), offset=offset, returned_fields=len(page),
                next_offset=offset+len(page) if offset+len(page) < len(entries) else None,
                complete=offset == 0 and len(entries) <= limit and not unavailable,
                unavailable_locations=sorted(set(unavailable)))


def _identity(sessions, run, step, file, files, *, associate):
    origin = files.get('source')
    if associate and origin is None:
        # Figure association follows the accepted cell axis through changes to X.
        # The overlay still validates the identities and order of every cell.
        try:
            origin = original_source(sessions._application.run_store, run.run_id, step.step_id, cell_axis=True, state=run)
        except (ValueError, OSError, KeyError):
            origin = None
    return dict(artifact_sha256=file['sha256'], accepted_step_sha256=accepted_step_digest(step),
                run_id=run.run_id, step_id=step.step_id, source_sha256=origin and origin['sha256'])


def _column(sessions, run, step, selected, *, associate=False, include_numeric=False, output_key=None):
    from agent.tools.analysis.categorical import observations
    location, name = selected.split(':', 1)
    files = _files(sessions, run, step, output_key)
    file = files[location]
    ids, values = observations(file['path'], file['sha256'], name, include_numeric=include_numeric)
    identity = _identity(sessions, run, step, file, files, associate=associate)
    identity.update(field=name, location=location, role=_role(step, location, name, file))
    if location == 'source':
        # A source field must describe the exact entity axis of this result.
        own = files.get('result')
        if own is not None and (own['path'], own['sha256']) != (file['path'], file['sha256']):
            from agent.tools.analysis.categorical import axis, require_same_cells
            require_same_cells(ids, axis(own['path'], own['sha256']),
                left_source=file['sha256'], right_source=own['sha256'])
    return ids, values, identity


def qualified_sources(left, right):
    """The existing W2 publication relationship, without entity matching."""
    if (left['artifact_sha256'] == right['artifact_sha256']
            and all(left[k] == right[k] for k in ('run_id', 'step_id', 'accepted_step_sha256'))):
        return 'same_registered_artifact' if left['run_id'] is None else 'same_accepted_artifact'
    if (left['source_sha256'] is not None and left['source_sha256'] == right['source_sha256']
            or left.get('cell_source') and left['source_sha256'] == right['artifact_sha256']):
        return 'exact_original_source'
    if (left.get('neighbors_identity_sha256') is not None
            and left.get('neighbors_identity_sha256') == right.get('neighbors_identity_sha256')):
        return 'same_qualified_neighbors'
    raise ValueError('Accepted sources have no qualified scientific population relationship.')


def _registered_file(sessions, selected):
    from .local_resources import LocalResourceAdmission
    record = LocalResourceAdmission(sessions._application._workspace).load(selected['resource_id'])
    if record.record_sha256 != selected['record_sha256'] or record.source_sha256 != selected['source_sha256']:
        raise ValueError('Changed registered visualization source.')
    return dict(path=record.source_path, sha256=record.source_sha256)


def _coordinate_input(sessions, coordinate, *, include_tsne=False):
    """Bind the chosen layout to the file that actually supplies its cell axis."""
    from agent.tools.analysis import categorical as owner
    if 'registered_source' in coordinate:
        from agent.tools.analysis.cell_result import layout_method
        selected, slot = coordinate['registered_source'], coordinate['slot']
        file = _registered_file(sessions, selected)
        before = snapshots([file['path']])
        ids, xy = owner.coordinates(file['path'], file['sha256'], slot)
        identity = dict(artifact_sha256=file['sha256'], source_sha256=file['sha256'],
                        run_id=None, step_id=None, accepted_step_sha256=None)
        source = dict(registered_source=selected, artifact_kind='registered_h5ad', role='coordinates',
            artifact_path=file['path'], integrity=dict(sha256=file['sha256']), source_sha256=file['sha256'],
            field='obsm:' + slot, coordinate_method=layout_method(slot))
        return ids, xy, identity, source, before
    store = sessions._application.run_store
    accepted = _accepted_step(store, coordinate['run_id'], coordinate['step_id'])
    cs, _, cr = accepted
    if (accepted_step_digest(cs) != coordinate['accepted_step_sha256']
            or coordinate['output_key'] not in cs.result):
        raise ValueError('Changed accepted visualization input.')
    capability = handoff(store, cr.run_id, cs.step_id, include_inherited_coordinates=True, accepted=accepted)
    if not capability or not include_tsne and capability.get('coordinate_method') == 'tl.tsne':
        raise ValueError('Select a compatible accepted coordinate result.')
    file = capability['file']
    before = snapshots([file['path']])
    origin = capability.get('source') or capability.get('cell_source')
    if cs.tool_name in EVALUATIONS:
        import h5py
        from agent.tools._file_identity import checked_file
        with h5py.File(checked_file(file['path'], file['sha256'])) as handle:
            slot = coordinate.get('slot')
            slots = owner.layout_slots(handle)
            if not slot:
                slot, = slots
            if slot not in slots:
                raise ValueError('Select a saved UMAP.')
            ids, xy = owner.coordinate_values(handle, slot)
            if cs.tool_name == 'evaluate_reference_integration':
                origin, = cs.verification.artifact_authority['historical_sources']
            elif 'uns/layout/source_sha256' in handle:
                sha = handle['uns/layout/source_sha256'].asstr()[()]
                if cs.tool_name == 'evaluate_cell_clustering':
                    key = 'analysis_path' if handle['uns/layout/source'].asstr()[()] == 'analysis' else 'reference_h5ad_path'
                    origin = dict(path=cs.result[key], sha256=sha)
                else:
                    origin = next((pin for pin in cs.verification.artifact_authority['historical_sources']
                                   if pin['sha256'] == sha), None)
    else:
        slot = capability['coordinates']
        ids, xy = owner.coordinates(file['path'], file['sha256'], slot)
    if parent_step := capability.get('coordinate_origin'):
        producer, _, _ = _accepted_step(store, parent_step['run_id'], parent_step['step_id'])
        parent = result_file(producer.tool_name, producer.result)
        original_ids, original_xy = owner.coordinates(parent['path'], parent['sha256'], slot)
        owner.require_same_cells(ids, original_ids, left_source=file['sha256'], right_source=parent['sha256'])
        import numpy as np
        if xy.dtype != original_xy.dtype or not np.array_equal(xy, original_xy):
            raise ValueError('Retained coordinates differ from the accepted coordinate producer.')
    identity = dict(artifact_sha256=file['sha256'], run_id=cr.run_id, step_id=cs.step_id,
                    cell_source=origin if cs.tool_name in EVALUATIONS else None,
                    accepted_step_sha256=coordinate['accepted_step_sha256'], source_sha256=origin and origin['sha256'])
    coordinate_source = dict(producing_step_id=cs.step_id, tool_name=cs.tool_name,
        result_field=capability['path_field'], artifact_kind=('native_matrix_h5ad'
            if capability['path_field'] == 'matrix_path' else 'cell_umap_h5ad'),
        artifact_path=file['path'], integrity=dict(sha256=file['sha256']),
        role='coordinates', accepted_output=dict(coordinate), field='obsm:' + slot,
        source_sha256=identity['source_sha256'],
        **({'coordinate_method': 't-SNE'} if capability.get('coordinate_method') == 'tl.tsne' else {}))
    return ids, xy, identity, coordinate_source, before


def _color_fields(sessions, coordinate_data, operand, location, names):
    """Read each contributing observation axis and its requested columns together."""
    import h5py
    from agent.tools._file_identity import checked_file
    from agent.tools.analysis import categorical as owner
    from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value

    ids, xy, identity, coordinate_source, before = coordinate_data
    selected = operand.get('registered_source')
    if selected:
        if location != 'source':
            raise ValueError('Select an original observation field.')
        if selected == coordinate_source.get('registered_source'):
            file = dict(path=coordinate_source['artifact_path'], sha256=identity['artifact_sha256'])
            other = identity
        else:
            file = _registered_file(sessions, selected)
            other = dict(artifact_sha256=file['sha256'], source_sha256=file['sha256'],
                         run_id=None, step_id=None, accepted_step_sha256=None)
        source = dict(registered_source=selected)
    else:
        step, _, run = _accepted_step(sessions._application.run_store, operand['run_id'], operand['step_id'])
        if (accepted_step_digest(step) != operand['accepted_step_sha256']
                or operand['output_key'] not in step.result or step.tool_name not in CATEGORICAL_TOOLS):
            raise ValueError('Changed accepted visualization input.')
        files = _files(sessions, run, step, operand['output_key'])
        if identity.get('cell_source') and operand == coordinate_source['accepted_output']:
            files['source'] = dict(identity['cell_source'], role='evaluation_source_observation')
        file = files[location]
        other = _identity(sessions, run, step, file, files, associate=True)
        source = dict(producing_step_id=step.step_id, tool_name=step.tool_name,
            **(dict(run_id=run.run_id, accepted_step_sha256=operand['accepted_step_sha256'])
               if operand.get('accepted_dependency') else dict(accepted_output=operand)))
        if location == 'result':
            source['result_field'] = (operand['output_key'] if step.tool_name in (*EVALUATIONS, 'split_cells')
                                      else describe(step.tool_name, step.result)['path_field'])
    basis = qualified_sources(identity, other)
    same = file['sha256'] == identity['artifact_sha256']
    if file['path'] not in before:
        before = before | snapshots([file['path']])
    path = file['path']
    if not same or path != coordinate_source['artifact_path']:
        checked_file(path, file['sha256'])
    with h5py.File(path, 'r') as handle:
        offered = owner.fields(handle, include_numeric=True)
        fields = [k for k in names if k in offered and not _unsafe_fact_field(k) and not _unsafe_fact_value(k)]
        obs = owner.selected_observations(handle, fields, include_index=not same)
        if not selected and location == 'result' and step.tool_name == 'predict_cell_types':
            classifier = owner.annotation_fields(handle, fields)
        else:
            classifier = None
    if not same:
        available = owner.ordered_ids(obs.index, source='Coloring')
        if identity.get('cell_source') and basis == 'exact_original_source' and ids != available:
            obs = obs.iloc[owner.matching_positions(ids, obs.index, source='Coloring')]
        else:
            owner.require_same_cells(ids, available)
    if not selected and location == 'source' and (own := files.get('result')):
        if own['sha256'] not in (file['sha256'], identity['artifact_sha256']):
            owner.require_same_cells(ids, owner.axis(own['path'], own['sha256']))
    source.update(role='categories', artifact_kind='categorical_observations', artifact_path=file['path'],
                  integrity=dict(sha256=file['sha256']), source_sha256=other['source_sha256'])
    from agent.tools.analysis.embedding_analysis import _cell_order_digest
    correspondence = dict(basis=basis, n_cells=len(ids), cell_order_sha256=_cell_order_digest(ids))
    plots = {}
    for name in fields:
        labels = obs[name]
        categories = None
        if not owner.is_continuous(labels):
            try:
                categories = owner._labels(labels)
            except ValueError:
                continue
            if any(_unsafe_fact_value(label) for label in categories[1].values()):
                continue
        role = ('supplied_source_observation; biological validity not assessed' if selected else
                _role(step, location, name, file, classifier_fields=classifier))
        field = location + ':' + name
        plots[field] = dict(before=before, cell_ids=ids, coordinates=xy, labels=labels, categories=categories, field=field,
            sources=[coordinate_source, dict(source, field=field, observation_role=role)], correspondence=correspondence)
    return plots


def cell_overlay(sessions, coordinate, categories, field, *, coordinate_data=None):
    location, name = field.split(':', 1)
    plots = _color_fields(sessions, coordinate_data or _coordinate_input(sessions, coordinate),
                          categories, location, [name])
    if field not in plots:
        raise ValueError('Select an exact eligible observation field.')
    return plots[field]


def marker_activity_overlay(sessions, coordinate, activity):
    """Combine accepted UMAP and native Gene Activity through existing source qualification."""
    from agent.tools.analysis import hierarchical_annotation
    from agent.report.annotation_visualization import marker_activity_input
    store = sessions._application.run_store
    ids, xy, identity, coordinate_source, before = _coordinate_input(sessions, coordinate)
    step, _, run = _accepted_step(store, activity['run_id'], activity['step_id'])
    if (accepted_step_digest(step) != activity['accepted_step_sha256']
            or step.tool_name != 'annotate_scATAC_cell_types' or activity['output_key'] not in step.result):
        raise ValueError('Select an accepted native annotation with per-cell Gene Activity.')
    result = step.result
    data = hierarchical_annotation.presentation_data(result['manifest_path'], result['manifest_sha256'],
                                                      marker_only=True, before=before)
    other_identity = dict(artifact_sha256=result['manifest_sha256'], source_sha256=data['source_sha256'],
        run_id=run.run_id, step_id=step.step_id, accepted_step_sha256=activity['accepted_step_sha256'])
    basis = qualified_sources(identity, other_identity)
    sources = [coordinate_source]
    for pin in data['sources']:
        manifest = pin['path'] == result['manifest_path']
        sources.append(dict(producing_step_id=step.step_id, tool_name=step.tool_name,
            artifact_kind='scatac_cell_type_annotation_manifest_json' if manifest else 'native_annotation_sidecar',
            artifact_path=pin['path'], integrity=dict(sha256=pin['sha256']), role='activity',
            source_sha256=data['source_sha256'],
            **(dict(accepted_output=dict(activity), field='native:GeneActivity') if manifest else {})))
    markers = marker_activity_input(data, ids, xy, sources, basis=basis)
    markers['before'] = before
    return markers


def captured_group(state, captured, handle):
    """Resolve a captured group or one of its exact offered output aliases."""
    from .turn_context import result_groups
    matches = [g for g in result_groups(captured, state)
               if handle == g['handle'] or any(handle == m.get('handle') for m in g['members'])]
    if len(matches) != 1:
        raise ValueError('Select an explicitly captured accepted result.')
    return matches[0]


def _captured_output(sessions, state, origin, handle):
    """Resolve the shared captured result selection to its accepted locator."""
    from dataclasses import asdict
    item = captured_group(state, origin.snapshot, handle)['canonical']
    revision = next(r for r in state.revisions if r.revision_id == item['revision_id'])
    output = next(o for o in revision.outputs if o.name == item['output_name'])
    sessions._validate_locator(output)
    return dict(asdict(output), revision_id=revision.revision_id)


def _selected_output(sessions, state, interaction, purpose):
    outputs = _selected_outputs(sessions, state, interaction, purpose)
    if len(outputs) != 1:
        raise ValueError('Select exactly one result for the requested purpose.')
    return outputs[0]


def _selected_outputs(sessions, state, interaction, purpose):
    """Resolve an explicit output purpose without tool/order inference."""
    from dataclasses import asdict
    from .session_state import selection_uses
    from .dialogue_execution import delivery_source
    turn = state.turn(interaction.turn_id)
    source, _ = delivery_source(state, interaction)
    selected = [s for s in state.turn(source.turn_id).selections if purpose in selection_uses(s)]
    if not selected:
        raise ValueError('Select a new result for the requested purpose.')
    revisions = [r for r in state.revisions if r.revision_id == turn.revision_id
                 and r.turn_id == interaction.turn_id and r.run_id == turn.run_id]
    if len(revisions) != 1:
        raise ValueError('The requested new result has not been accepted.')
    locators = []
    for choice in selected:
        output, = [o for o in revisions[0].outputs if (o.name, o.step_id, o.output_key)
                    == (choice.name, choice.step_id, choice.output_key)]
        sessions._validate_locator(output)
        locators.append(dict(asdict(output), revision_id=revisions[0].revision_id))
    return locators


def _captured_source_binding(origin):
    """Use the exact ordered source offer shown to the interpreter."""
    from .local_resources import available_input_view, LocalResourceAdmission
    if origin.snapshot.get('dialogue', {}).get('source_view') is not None:
        return LocalResourceAdmission._submission_binding(origin.snapshot['dialogue']['source_view'])
    if (origin.submission or {}).get('candidate_input') is not None:
        from .raw_handoff import _candidate_view
        viewed = _candidate_view(origin)
    else:
        viewed = available_input_view(origin, allow_empty=True)
    return LocalResourceAdmission._submission_binding(viewed.submission)


def _captured_source(sessions, session_id, origin, handle):
    """Resolve the same captured registration offered by typed role admission."""
    from .local_resources import LocalResourceAdmission
    binding = _captured_source_binding(origin)
    members = (binding.members if hasattr(binding, 'members') else
               (dict(resource_id=binding.resource_id, record_sha256=binding.record_sha256),))
    index = int(handle.split('.')[1])
    if not 0 <= index < len(members):
        raise ValueError('Select an explicitly captured source.')
    member = members[index]
    owner = LocalResourceAdmission(sessions._application._workspace)
    record = owner.load(member['resource_id'])
    if record.record_sha256 != member['record_sha256'] or record.session_id not in (None, session_id):
        raise ValueError('Changed or unavailable captured visualization source.')
    return dict(registered_source=dict(resource_id=record.resource_id,
        record_sha256=record.record_sha256, source_sha256=record.source_sha256))


def comparison_inputs(sessions, session_id, interaction):
    """Bind captured/new comparison operands to exact accepted targets.

    This selects sources only. Existing evidence readers still own scientific
    field eligibility, population correspondence and ordered-axis checks.
    """
    from .dialogue_execution import delivery_source
    from agent.schemas.orchestration import _serialize
    state = sessions.load(session_id)
    _, origin = delivery_source(state, interaction)
    request = (origin.admitted or {}).get('comparison')
    if request is None:
        return None
    def target(operand):
        output = (_selected_output(sessions, state, interaction, 'comparison_result')
                  if operand == 'new' else _captured_output(sessions, state, origin, operand))
        return dict(revision_id=output['revision_id'], output_name=output['name'],
                    accepted_step_sha256=output['accepted_step_sha256'], subject=None)
    return target(request['left']), target(request['right']), _serialize(request['detail'])


def visualization_inputs(sessions, session_id, interaction):
    """Resolve one precise request against its accepted outputs and capture."""
    from .dialogue_execution import delivery_source
    state = sessions.load(session_id)
    _, origin = delivery_source(state, interaction)
    drawing = (origin.admitted or {}).get('visualization')
    if drawing is None:
        return None
    if drawing.get('kind') == 'evaluation_plot':
        handle = drawing['source']
        selected = (_captured_source(sessions, session_id, origin, handle) if handle.startswith('source.')
                    else _captured_output(sessions, state, origin, handle))
        declaration = drawing.get('confusion_input')
        units = declaration['value'] if declaration and declaration['evidence'] in origin.utterance else None
        return dict(selected=selected, views=drawing['views'], confusion_input=units)
    if drawing.get('kind') == 'qc':
        return (_captured_output(sessions, state, origin, drawing['source']),)
    if drawing.get('kind') == 'marker_activity_umap':
        return tuple(_captured_output(sessions, state, origin, drawing[role]) for role in ('coordinates', 'activity'))
    coordinates = (_selected_output(sessions, state, interaction, 'visualization_coordinates')
                   if drawing['coordinates'] == 'new' else _captured_output(sessions, state, origin, drawing['coordinates']))
    if drawing['labels'].startswith('source.'):
        labels = _captured_source(sessions, session_id, origin, drawing['labels'])
    else:
        labels = (_selected_output(sessions, state, interaction, 'visualization_labels')
                  if drawing['labels'] == 'new' else _captured_output(sessions, state, origin, drawing['labels']))
    return coordinates, labels, drawing['field']


def coordinate_plot_request(sessions, session_id, interaction):
    """Bind the captured plot request to the exact accepted science turn."""
    from .dialogue_execution import delivery_source
    state = sessions.load(session_id)
    continuation = (interaction.admitted or {}).get('visualization_continuation')
    source_turn = (interaction if continuation is None else
                   next(i for i in state.interactions if i.turn_id == continuation['source_turn_id']))
    _, origin = delivery_source(state, source_turn)
    drawing = (origin.admitted or {}).get('visualization')
    if drawing is None or drawing.get('kind') != 'coordinate_plot':
        return None
    return state, source_turn, origin, drawing, {} if continuation is None else continuation['choices']


def _ancestral_overlay(sessions, state, coordinate, field, coordinate_data):
    """Read a missing retained field from a verified cell ancestor."""
    from dataclasses import asdict

    store = sessions._application.run_store
    for run_id, step, _ in analysis_lineage(store, coordinate['run_id'], coordinate['step_id'], cell_axis=True)[1:]:
        descriptor = describe(step.tool_name, step.result)
        if descriptor is None:
            continue
        digest = accepted_step_digest(step)
        ancestor = next((dict(asdict(output), revision_id=revision.revision_id)
            for revision in reversed(state.revisions) for output in revision.outputs
            if (output.run_id, output.step_id, output.accepted_step_sha256, output.output_key)
                == (run_id, step.step_id, digest, descriptor['path_field'])), None)
        if ancestor is None:
            ancestor = dict(run_id=run_id, step_id=step.step_id, accepted_step_sha256=digest,
                            output_key=descriptor['path_field'], accepted_dependency=True)
        try:
            return cell_overlay(sessions, coordinate, ancestor, field, coordinate_data=coordinate_data)
        except (KeyError, ValueError):
            continue
    raise ValueError('The selected field is unavailable on the verified cell lineage.')


def coordinate_plot_inputs(sessions, session_id, request):
    """Resolve individual fields using the accepted overlay and observation owners."""
    state, source_turn, origin, drawing, choices = request

    def output(operand, purpose):
        if operand == 'new':
            return _selected_output(sessions, state, source_turn, 'visualization_' + purpose)
        handle, _, slot = operand.partition(':')
        item = (_captured_source(sessions, session_id, origin, handle) if handle.startswith('source.')
                else _captured_output(sessions, state, origin, handle))
        if slot:
            item['slot'] = slot
        return item

    coordinates = (_selected_outputs(sessions, state, source_turn, 'visualization_coordinates')
                   if drawing['coordinates'] == 'new' else [output(drawing['coordinates'], 'coordinates')])
    plots, outcomes = [], []
    for coordinate in coordinates:
        views, rows = _layout_views(sessions, state, drawing, choices, coordinate, output, len(outcomes))
        plots.extend(views)
        outcomes.extend(rows)
    identity = coordinates[0] if len(coordinates) == 1 else dict(
        revision_id=coordinates[0]['revision_id'], names=[item['name'] for item in coordinates])
    return identity, tuple(plots), tuple(outcomes)


def _layout_views(sessions, state, drawing, choices, coordinate, output, offset):
    coordinate_data = _coordinate_input(sessions, coordinate, include_tsne=True)
    ids, xy, _, source, before = coordinate_data
    from agent.tools.analysis.embedding_analysis import _cell_order_digest
    plots, outcomes = [], []
    if not drawing['colorings']:
        plots.append(dict(before=before, request_index=offset, cell_ids=ids, coordinates=xy, labels=None, field=None, sources=[source],
                          correspondence=dict(basis=qualified_sources(coordinate_data[2], coordinate_data[2]), n_cells=len(ids),
                                              cell_order_sha256=_cell_order_digest(ids))))
        outcomes.append(dict(index=offset, status='ready', fields=[]))
    requests, grouped = [], {}
    for index, coloring in enumerate(drawing['colorings'], offset):
        proposed = [choices[str(index)]] if str(index) in choices else list(coloring['fields'])
        if '@reference' in proposed and 'run_id' in coordinate:
            app = sessions._application
            fields = observation_choices(app.run_store, app.registry, coordinate['run_id'], coordinate['step_id'])
            inferred = ['result:' + item['field'] for item in fields if item['role'] in ('reference', 'ground_truth')]
            proposed = list(dict.fromkeys(f for field in proposed
                for f in (inferred if field == '@reference' else [field])))
        operand = coloring['labels']
        actual = {}
        for field in proposed:
            name = field
            if field == '@grouping' and 'run_id' in coordinate:
                grouping = handoff(sessions._application.run_store, coordinate['run_id'], coordinate['step_id'])['groups']
                if grouping:
                    name = 'result:' + grouping['field']
            if ':' in name:
                location, column = name.split(':', 1)
                actual[field] = name
                grouped.setdefault((operand, location), []).append(column)
        requests.append((operand, proposed, actual))

    available = {}
    for (operand, location), names in grouped.items():
        try:
            labels = coordinate if operand == 'coordinates' else output(operand, 'labels')
            fields = _color_fields(sessions, coordinate_data, labels, location, list(dict.fromkeys(names)))
            available.update(((operand, field), value) for field, value in fields.items())
        except (ValueError, OSError, KeyError, RuntimeError, StopIteration):
            continue
    for index, (operand, proposed, actual) in enumerate(requests, offset):
        candidates = []
        for field, name in actual.items():
            plot = available.get((operand, name))
            if plot is None and operand == 'coordinates' and 'run_id' in coordinate and name.startswith('result:'):
                try:
                    plot = _ancestral_overlay(sessions, state, coordinate, name, coordinate_data)
                except (ValueError, OSError, KeyError, RuntimeError, StopIteration):
                    continue
            if plot is not None:
                candidates.append((field, dict(plot, request_index=index)))
        if len(candidates) == 1:
            plots.append(candidates[0][1])
            outcomes.append(dict(index=index, status='ready', fields=[candidates[0][1]['field']]))
        elif len(candidates) > 1:
            options = []
            for field, plot in candidates:
                count = None if plot['categories'] is None else len(set(plot['categories'][0]) - {None})
                options.append(dict(field=field, label=plot['field'].split(':', 1)[1], count=count))
            outcomes.append(dict(index=index, status='ambiguous', fields=proposed, options=options))
        else:
            outcomes.append(dict(index=index, status='unavailable', fields=proposed))
    return plots, outcomes


def qc_plot(sessions, selected):
    """Read pinned native QC ancestry; never compute QC or select cells again."""
    from agent.orchestration.verification_authority import _accepted
    from agent.report.visualization import _qc_input
    store = sessions._application.run_store
    run_id, step_id = selected['run_id'], selected['step_id']
    rows = []
    while True:
        step, _, run = _accepted_step(store, run_id, step_id)
        _accepted(store, run_id, step_id)
        if not rows and accepted_step_digest(step) != selected['accepted_step_sha256']:
            raise ValueError('Changed accepted QC selection.')
        if step.tool_name != 'run_snapatac2' or not step.result.get('matrix_path'):
            break
        rows.append((run_id, step))
        planned = next(s for s in run.plan.steps if s.step_id == step_id)
        if not isinstance(planned.arguments.get('input_path'), (StepOutputRef, PriorOutputRef)):
            break
        run_id, step_id = dependency(store, run_id, step_id, 'input_path')
    value = _qc_input(rows)
    pin = next(s for _, s in rows if s.step_id == selected['step_id']).result
    value['sources'].append(dict(producing_step_id=selected['step_id'], tool_name=rows[0][1].tool_name,
        artifact_kind='native_matrix_h5ad', artifact_path=pin['matrix_path'],
        integrity=dict(sha256=pin['matrix_sha256']), role='qc', accepted_output=dict(selected)))
    return value


def export_inputs(sessions, session_id, interaction):
    """Bind one captured export selection; W4 owns composition eligibility."""
    from .dialogue_execution import _received_origin
    from .turn_decisions import _validate_export
    state = sessions.load(session_id)
    origin = _received_origin(interaction, state.interactions)
    request = (origin.admitted or {}).get('export')
    if request is None:
        return None
    _validate_export(request)
    measurement = request['measurement']
    source = (_captured_source(sessions, session_id, origin, measurement)
              if measurement.startswith('source.') else
              dict(accepted_output=_captured_output(sessions, state, origin, measurement)))
    return dict(measurement=source, **{slot: [dict(
        accepted_output=_captured_output(sessions, state, origin, row['output']),
        field=row['field'], destination=row['destination']) for row in request[slot]]
        for slot in ('observations', 'representations')})


def read(sessions, state, run, step, request, *, output_key=None):
    from .dialogue_evidence import EvidenceFact, _accepted, _one, _bytes, MAX_FACT_BYTES, _Unavailable
    from agent.tools.analysis import categorical as owner
    if request.section == 'categorical_fields':
        value = inventory(sessions, run, step, offset=request.offset, limit=request.limit, field=request.field, output_key=output_key)
        return (EvidenceFact('categorical_fields', 'available', value,
                            reason='on_demand_accepted_result_metadata'),)
    left_ids, left, left_source = _column(sessions, run, step, request.field,
                                       associate=request.section == 'category_association', output_key=output_key)
    sources = [left_source]
    if request.section == 'category_counts':
        value = owner.counts(left, offset=request.offset, limit=request.limit)
    else:
        other_run, other_step, other_key = run, step, output_key
        if request.comparison is not None:
            other = request.comparison
            other_revision = _one([r for r in state.revisions if r.revision_id == other['revision_id']])
            other_output = _one([o for o in other_revision.outputs if o.name == other['output_name']
                and o.accepted_step_sha256 == other['accepted_step_sha256']])
            other_run, other_step, _, _, _ = _accepted(sessions, state, other_revision, other_output)
            other_key = other_output.output_key
        right_ids, right, right_source = _column(sessions, other_run, other_step, request.other_field, associate=True, output_key=other_key)
        try:
            qualified_sources(left_source, right_source)
        except ValueError as exc:
            raise _Unavailable('categorical_source_mismatch') from exc
        try:
            value = owner.association(left_ids, left, right_ids, right, offset=request.offset, limit=request.limit,
                left_source=left_source['artifact_sha256'], right_source=right_source['artifact_sha256'])
        except ValueError as exc:
            raise _Unavailable('categorical_axis_mismatch') from exc
        sources.append(right_source)
    value['fields'] = [dict(field=s['field'], location=s['location'], role=s['role']) for s in sources]
    from agent.tools.analysis.embedding_analysis import _cell_order_digest
    derivation = dict(read_version=owner.READ_VERSION, sources=sources,
                      request=dict(section=request.section, field=request.field, other_field=request.other_field,
                                   offset=request.offset, limit=request.limit),
                      cell_order_sha256=_cell_order_digest(left_ids),
                      comparison=None if request.comparison is None else dict(request.comparison))
    # Whole values retain the existing budget. A too-large record is explicit;
    # callers can select a smaller page without pretending it was complete.
    omitted = len(_bytes(value)) > MAX_FACT_BYTES
    return (EvidenceFact(request.section, 'omitted' if omitted else 'available', None if omitted else value,
        source_pointer='/obs', reason='field_size_limit' if omitted else 'on_demand_accepted_result_read',
        artifact_name='accepted_categorical_observations', artifact_sha256=left_source['artifact_sha256'],
        derivation=derivation),)


def _annotation_source_sha(step):
    from agent.tools.analysis.hierarchical_annotation import read_evidence as read
    return read(step.result['hierarchy_path'], step.result['hierarchy_sha256'])['source']['sha256']
