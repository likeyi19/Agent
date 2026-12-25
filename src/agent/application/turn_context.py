"""Metadata-only turn snapshots. Executable trust is checked later by M15.3."""
from collections.abc import Mapping
from pathlib import Path
from agent.schemas.orchestration import _serialize, freeze_json_mapping
from .session_state import OutputLocator
from .turn_decisions import IntentError
from .session_state import digest



def _json_type(value):
    if value is None:
        return 'null'
    if isinstance(value, Mapping):
        return 'object'
    if isinstance(value, tuple):
        return 'array'
    return {str: 'string', int: 'integer', float: 'number', bool: 'boolean'}[type(value)]


def supplied_input_context(inputs, registry):
    """Project registered names and data types only. Resolve bundles at the selected call."""
    values = freeze_json_mapping({} if inputs is None else inputs, 'execution_inputs')
    names = values.keys() & registry.request_names if values else ()
    return dict(present=bool(values),
                fields=[dict(name=k, json_type=_json_type(values[k])) for k in sorted(names)],
                omitted_count=len(values) - len(names))


def stored_step(sessions, locator):
    locator = OutputLocator(**locator) if isinstance(locator, dict) else locator
    state = sessions._validate_locators((locator,))[locator.run_id]
    return next(s for s in state.steps if s.step_id == locator.step_id)


def result_reference(sessions, state, identity, *, step=None):
    """Read a display label from the exact selected Revision and publication."""
    if 'object_id' in identity:
        identity = next((g['canonical'] for g in result_groups({'dialogue': {'direct': True}}, state)
                         if g['handle'] == identity['object_id']), None)
        if identity is None:
            return None
    revision_id = identity['revision_id']
    for number, revision in enumerate(state.results, 1):
        if revision.revision_id == revision_id:
            break
    else:
        return None
    locator = next((o for o in revision.outputs if o.name == identity['output_name']
                    and o.accepted_step_sha256 == identity['accepted_step_sha256']), None)
    if locator is None:
        return None
    if locator.run_id != revision.run_id:  # Historical v1 alias
        number, revision = next((n, r) for n, r in enumerate(state.results, 1) if r.run_id == locator.run_id)
    from .responses import conversation_language
    label = locator.name
    try:
        if step is None:
            step = stored_step(sessions, locator)
        spec = sessions._application.registry.get(step.tool_name)
        if any(port.members[0].field_name == locator.output_key for _, port in spec.collection_members(step.result)):
            return dict(revision_id=revision_id, revision_number=number, output_name=locator.name, label=label,
                language=conversation_language(state.interactions, through_turn=revision.turn_id, historical_controls=True))
        semantic = spec.semantic_planning
        fields = set()
        for port in semantic.producer_ports if semantic else ():
            members = {member.field_name for member in port.members}
            if locator.output_key in members or locator.output_key == port.publication_output_field:
                fields.update({port.publication_output_field} if port.publication_output_field else
                              {key for key in members if key.endswith('_path')})
        if not fields and not locator.output_key.endswith('_path'):
            fields = {o.output_key for o in revision.outputs
                      if (o.run_id, o.step_id, o.accepted_step_sha256)
                      == (locator.run_id, locator.step_id, locator.accepted_step_sha256) and o.output_key.endswith('_path')}
        field = next(iter(fields)) if len(fields) == 1 else locator.output_key
        value = step.result.get(field) if field.endswith('_path') else None
        filename = Path(value).name if isinstance(value, str) else ''
        if 0 < len(filename) and filename.isprintable() and '\\' not in filename:
            label = filename
            if any(other.run_id == locator.run_id and other.step_id != locator.step_id
                   and other.output_key == locator.output_key for other in revision.outputs):
                run = sessions._application.run_store.load(locator.run_id)
                if any(s.step_id != locator.step_id and isinstance((s.result or {}).get(field), str)
                       and Path(s.result[field]).name == filename for s in run.steps):
                    label = f'{locator.name} · {filename}'
    except (RuntimeError, ValueError, LookupError, OSError):
        pass
    return dict(revision_id=revision_id, revision_number=number, output_name=locator.name, label=label,
                language=conversation_language(state.interactions, through_turn=revision.turn_id, historical_controls=True))


def result_groups(captured, state):
    """Address results by producing Run, step and actual output field.

    Historical responses keep their original local handles. New interactions
    only need the boundary of the Session at the time of the decision.
    """
    dialogue = captured.get('dialogue', {})
    legacy = dialogue.get('outputs') if 'turn_count' not in dialogue else None
    by_id = {r.revision_id: r for r in state.results}
    grouped = {}
    if legacy is not None:
        rows = [(item, next(o for o in by_id[item['revision_id']].outputs if o.name == item['output_name']))
                for item in legacy]
    else:
        rows = []
        versions = {rid: n for n, rid in enumerate(by_id, 1)}
        for index, turn in enumerate(state.turns[:dialogue.get('turn_count')]):
            for pos, output in enumerate(turn.outputs):
                if output.run_id != turn.run_id:
                    continue  # v1 alias, already available on its producer
                rid = turn.revision_id
                identity = (output.identity
                            if dialogue.get('direct') else f'r{index}' + (f'_{pos}' if pos else ''))
                item = dict(handle=identity, revision_id=rid,
                    output_name=output.name, accepted_step_sha256=output.accepted_step_sha256,
                    version=versions[rid], relations=[k for k,v in captured.get('relations', {}).items() if v == rid])
                rows.append((item, output))
    for item, output in rows:
        if item['accepted_step_sha256'] != output.accepted_step_sha256:
            raise IntentError('unavailable_context')
        key = (item['revision_id'], output.run_id, output.step_id)
        if dialogue.get('direct'):
            key = (output.identity,)
        elif output.output_key.startswith('dataset_') and output.output_key.endswith('_path'):
            key += (output.output_key,)
        grouped.setdefault(key, []).append((item, output))
    groups = []
    for key, members in grouped.items():
        canonical, locator = min(members, key=lambda pair: (pair[1].name, pair[1].output_key))
        handle = f'g{len(groups)}' if legacy is not None else 'g' + members[0][0]['handle'][1:]
        if dialogue.get('direct'):
            handle = locator.identity
        groups.append(dict(handle=handle, members=[item for item, _ in members], canonical=canonical,
                           locator=locator, outputs=[o for _, o in members]))
    return groups


def offered_groups(sessions, state, interaction):
    """Use this request's offer only for its own interaction."""
    if getattr(sessions, '_offered_turn', None) == interaction.turn_id:
        return sessions._offered_groups
    return result_groups(interaction.snapshot, state)


def input_origins(state, groups, files):
    """Project ordered, direct inputs from recorded argument bindings."""
    from agent.schemas import StepOutputRef
    from agent.schemas.prior_output import PriorOutputRef
    from agent.schemas.orchestration import argument_items
    from .scientific_context import registered_members
    products, members = {}, {}
    for group in groups:
        for output in group['outputs']:
            key = output.run_id, output.step_id
            members[(*key, output.output_key)] = group['handle']
            if not output.object_id:
                products[key] = group['handle']
    interactions = {i.turn_id: i for i in state.interactions}
    sources = {}
    pins = {}
    for turn in state.results:
        origin = interactions.get(turn.turn_id)
        if origin is None:
            continue
        admitted = origin.admitted or {}
        submission = origin.submission or {}
        for step, arguments in admitted.get('file_inputs', {}).items():
            for name, rows in arguments.items():
                for row in rows:
                    pins[turn.run_id, step, name, row.get('index')] = dict(
                        source=row.get('object_id') or 'source.' + row['resource_id'], label=row['label'])
        registration = admitted.get('registered_input') or submission.get('registered_input') or {}
        if 'file_inputs' in admitted:
            continue
        by_path = {}
        for m in registered_members(registration):
            path = m['source_path']
            # Equal paths alone cannot distinguish separate registrations.
            by_path[path] = m if path not in by_path else None
        by_path = {path: files.get(m['resource_id'], dict(label=m['label']))
                   for path, m in by_path.items() if m is not None}
        if 'resource_id' in registration:
            path = submission.get('execution_inputs', {}).get('input_path')
            if path and registration['resource_id'] in files:
                by_path[path] = files[registration['resource_id']]
        sources[turn.run_id] = by_path

    def inputs(run_id, planned):
        result = []
        for argument, index, value in argument_items(planned.arguments):
            if isinstance(value, (StepOutputRef, PriorOutputRef)):
                parent = (run_id, value.step_id) if isinstance(value, StepOutputRef) else (
                    value.binding.run_id, value.binding.step_id)
                handle = members.get((*parent, value.output_key), products.get(parent))
                if handle:
                    result.append(dict(argument=argument, result=handle))
            elif pin := pins.get((run_id, planned.step_id, argument, index)):
                result.append(dict(argument=argument, **pin))
            elif isinstance(value, str) and value in sources.get(run_id, {}):
                result.append(dict(argument=argument, **sources[run_id][value]))
        return result
    return inputs


def result_steps(sessions, locators):
    """Load each accepted Run once for the captured set of outputs."""
    from agent.orchestration.verification_authority import _accepted_step
    identities = dict.fromkeys((o.run_id, o.step_id) for o in locators)
    runs = sessions._validate_locators(locators, getattr(sessions, '_discovery_runs', None))
    return {(rid, sid): _accepted_step(sessions._application.run_store, rid, sid, state=runs[rid])
            for rid, sid in identities}


def result_descriptions(sessions, state, captured, *, groups, accepted=None, offered=None):
    """One metadata projection for interpretation and planning, never authority.

    Accepted metadata and observed field identities describe available inputs.
    This projection produces no statistics and leaves omitted parameters unknown.
    """
    from .dialogue_execution import scientific_parameters
    from .dialogue_evidence import _unsafe_fact_value
    from .result_reading import _lineages, observation_choices
    from .structured_parameters import operation_arguments, recorded_native_kwargs
    pending = [g for g in groups if 'details' not in g]
    if not pending:
        return [dict(g['details']) for g in groups]
    locators = {g['handle']:g['locator'] for g in pending}
    if accepted is None:
        accepted = result_steps(sessions, locators.values())
    steps = {handle: accepted[o.run_id, o.step_id][0] for handle, o in locators.items()}
    parameters = scientific_parameters(sessions._application.registry,
                                       dict.fromkeys(step.tool_name for step in steps.values()))
    inputs = None
    for group in pending:
        item, locator = group['canonical'], group['locator']
        step, planned, run = accepted[locator.run_id, locator.step_id]
        spec = sessions._application.registry.get(step.tool_name)
        arguments = operation_arguments(step)
        values = []
        nested = step.result.get('parameters', {})
        if not isinstance(nested, Mapping):
            nested = {}
        for parameter in parameters:
            name = parameter['argument']
            if parameter['tool'] != step.tool_name:
                continue
            origin = 'accepted_argument'
            if name in arguments:
                value = _serialize(arguments[name])
            elif name in step.result:
                value, origin = _serialize(step.result[name]), 'owner_effective_value'
            elif name in nested:
                value, origin = _serialize(nested[name]), 'owner_effective_value'
            else:
                continue
            if name == 'kwargs' and spec.native_functions is not None:
                value = recorded_native_kwargs(step)
                origin = 'owner_effective_value'
            argument = spec.required_arguments.get(name, spec.optional_arguments.get(name))
            try:
                argument.validate(name, value)
            except (ValueError, TypeError):
                continue
            if not _unsafe_fact_value(value):
                scope = ({'native_function': arguments['function_name']}
                         if spec.native_functions is not None and arguments.get('function_name') else {})
                values.append(dict(argument=name, value=value, origin=origin, **scope))
        if 'derived_from' not in group:
            if inputs is None:
                inputs = input_origins(state, offered if offered is not None else groups, {})
            group['derived_from'] = inputs(locator.run_id, planned)
        from .result_reading import handoff, EVALUATIONS, evaluation_views
        app = sessions._application
        current = accepted[locator.run_id, locator.step_id]
        paths = _lineages(app.run_store, current, registry=app.registry)
        capability = handoff(app.run_store, locator.run_id, locator.step_id,
                             include_inherited_coordinates=True, accepted=current, lineages=paths, registry=app.registry)
        lineage = [(state.run_id, source, op) for source, op, state in paths[1]]
        observed = [row for row in observation_choices(sessions._application.run_store,
            sessions._application.registry, locator.run_id, locator.step_id, lineage=lineage)
            if not _unsafe_fact_value(row['field'])]
        result_parameters = step.result.get('parameters', {})
        graphs = [{key: graph[key] for key in ('function', 'neighbors_key', 'representation', 'dimensions', 'metric', 'n_neighbors', 'method', 'random_state')
                   if key in graph and (key != 'dimensions' or graph[key] is None)}
                  for graph in result_parameters.get('graph_inputs', ())]
        from agent.tools.analysis.categorical import fields, is_label_table
        from agent.tools.analysis.integration_evaluation import reference_slots
        from agent.tools.analysis.peak_h5ad import inspect, metadata_item, reference_batch
        import h5py
        capabilities = {}
        file = (capability.get('file') or {}).get('path') if capability else None
        collection = next((dict(name=name, ordinal=index)
            for index, (name, port) in enumerate(spec.collection_members(step.result), 1)
            if port.members[0].field_name == locator.output_key and not _unsafe_fact_value(name)), None)
        if collection is not None:
            file = step.result[locator.output_key]
        if file is None and spec.semantic_planning:
            file = next((step.result[member.field_name] for port in spec.semantic_planning.producer_ports
                         if port.name == 'dataset' for member in port.members
                         if member.name == 'dataset' and step.result.get(member.field_name)), None)
        produced = [slot for slot in step.result.get('result_slots', ())
                    if slot in ('uns.paga', 'obsm.X_diffmap', 'obs.dpt_pseudotime')]
        retained = []
        retained_candidates = ()
        if capability and capability.get('file') and capability['preserves_cell_identity'] and collection is None:
            retained_candidates = tuple(dict.fromkeys(
                slot for _, earlier, _ in lineage[1:]
                for slot in earlier.result.get('result_slots', ())
                if slot not in produced and slot.startswith(('obs.', 'obsm.', 'uns.')) and not _unsafe_fact_value(slot)))
        if file:
            try:
                if is_label_table(file):
                    columns = fields(file, include_numeric=True)
                else:
                    with h5py.File(file, 'r') as handle:
                        inspect(handle, require_matrix=False, observation_fields=())
                        columns = fields(handle, include_numeric=True)
                        retained = [slot for slot in retained_candidates
                                    if metadata_item(handle, slot.replace('.', '/', 1)) is not None]
                        if step.tool_name in EVALUATIONS and capability:
                            from agent.tools.analysis.categorical import layout_slots
                            slots = [slot for slot in layout_slots(handle) if not _unsafe_fact_value(slot)]
                            if slots:
                                capabilities['coordinate_slots'] = slots
                                capability['coordinates'] = slots[0] if len(slots) == 1 else None
                        capabilities.update(reference_slots(handle))
                        if capabilities and (key := reference_batch(handle)) in columns and not _unsafe_fact_value(key):
                            capabilities['batch_label'] = key
                observed_fields = [name for name in columns if not _unsafe_fact_value(name)]
                if observed_fields:
                    capabilities['obs_fields'] = observed_fields
            except (ValueError, OSError, KeyError):
                pass
        coordinate_origin = capability.get('coordinate_origin') if capability else None
        coordinate_result = step.result
        if coordinate_origin:
            coordinate_result = next(source.result for rid, source, _ in lineage
                if rid == coordinate_origin['run_id'] and source.step_id == coordinate_origin['step_id'])
        operations = coordinate_result.get('scientific_operations') or (coordinate_result,)
        latest_coordinate = next((op for op in reversed(operations)
            if '.tl.umap' in op.get('function_name', '') or '.tl.tsne' in op.get('function_name', '')), {})
        initialization = latest_coordinate.get('parameters', {}).get('kwargs', {}).get('init_pos')
        collections = []
        from agent.tools.analysis import cell_representation as representation
        if step.tool_name == representation.PT_TRAIN:
            manifest = step.verification.artifact_authority['resources']['manifest_identity']
            collections = representation.training_collections(manifest['training'])
        views = evaluation_views(step)
        group['details'] = dict(handle=group['handle'], **({'evaluation_views': list(views)} if views else {}), outputs=[m['handle'] for m in group['members']],
            canonical_output=item['handle'], tool=step.tool_name, version=item['version'],
            relations=list(item['relations']), uses=['reference'],
            result_contract=spec.result_contract.name,
            cell_capabilities=capabilities if capability is None else dict(capabilities,
                coordinates=capability['coordinates'],
                **({'coordinate_method': 't-SNE'} if capability.get('coordinate_method') == 'tl.tsne' else {}),
                grouping=None if capability['groups'] is None else capability['groups']['field'],
                **({'coordinates_inherited': True} if coordinate_origin else {}),
                **({'coordinate_initialization': initialization} if isinstance(initialization, str) else {}),
                **({'neighbor_graphs': graphs} if graphs else {}),
                **({'produced_slots': produced} if produced else {}),
                **({'retained_slots': retained} if retained else {})),
            available_outputs=sorted({o.output_key for o in group['outputs']}),
            **({'collections': collections} if collections else {}),
            parameters=values, **({'observation_choices': observed} if observed else {}),
            **({'collection_member': collection} if collection is not None else {}),
            derived_from=group['derived_from'])
    return [dict(g['details']) for g in groups]


def revision_results(sessions, state, revision):
    """Read one Run's results with the same identities as discovery."""
    captured = dict(relations={'current':state.active_revision_id}, dialogue={'direct':True})
    offered = result_groups(captured, state)
    groups = [g for g in offered if g['canonical']['revision_id'] == revision.revision_id]
    descriptions = result_descriptions(sessions, state, captured, groups=groups, offered=offered)
    return tuple(dict(description, canonical=group['canonical'], members=group['members'])
                 for group, description in zip(groups, descriptions))


def snapshot(sessions, state):
    relations = {}
    if state.active_revision_id:
        relations['current'] = state.active_revision_id
        current = next(r for r in state.results if r.revision_id == state.active_revision_id)
        if current.base_revision_id:
            relations['parent'] = current.base_revision_id
        if current.base_generation:
            previous = next((t.base_revision_id for t in reversed(state.turns)
                             if t.status == 'activated' and t.base_generation == state.generation - 1), None)
            if previous:
                relations['previous_active'] = previous
    return dict(relations=relations)


def public_context(captured):
    relations = captured['relations']
    return dict(relations=tuple(relations) + ('previous',) if relations else ('current',),
                previous_is_ambiguous=len({v for k, v in relations.items() if k != 'current'}) > 1)


def ordinary_clarification(captured, state):
    """Read bounded unresolved conversation through the captured previous-turn link.

    This is presentation context only: no new snapshot writer, task, source or
    declaration authority. Stop at any other completed activity/new task.
    """
    by_id = {i.turn_id: i for i in state.interactions}
    previous = captured.get('dialogue', {}).get('context', {}).get('previous_turn_id')
    rows = []
    seen = set()
    while previous is not None and previous not in seen:
        seen.add(previous)
        item = by_id.get(previous)
        if item is None or item.preparation is not None or item.prerequisite is not None:
            break
        admitted = item.admitted or {}
        shown = item.presentation or {}
        if (item.status == 'clarification' and admitted.get('kind') == 'clarify'
                and admitted.get('reason') == 'ambiguous_subject'):
            rows.append(dict(turn_id=item.turn_id, utterance=item.utterance,
                             question=shown.get('text')))
        elif (item.status == 'failed' and (shown.get('error') or {}).get('code') ==
              'INTERACTIVE_INTENT_BINDING_INVALID'):
            rows.append(dict(turn_id=item.turn_id, utterance=item.utterance,
                             question=None, status='interpretation_failed'))
        else:
            break
        previous = item.snapshot.get('dialogue', {}).get('context', {}).get('previous_turn_id')
    return list(reversed(rows))
