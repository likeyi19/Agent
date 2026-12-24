"""Research preparation before the existing execution reservation boundary.

Semantic acquisition returns a candidate. Scientific input owners resolve only
selected operations. This coordinator never runs a Runtime to ask a question.
"""
from dataclasses import asdict, replace

from agent.schemas import AgentRequest, PriorOutputRef, StepOutputRef
from agent.schemas.orchestration import _serialize
from agent.schemas.prior_output import PriorOutputBinding
from agent.orchestration.active_context import ActivePlanningContext, planning_context
from agent.orchestration.registry import PlanningSourceEligibility
from agent.orchestration.preparation_dependencies import accepted_source_identity, requirement_sources
from agent.orchestration.semantic_compiler import (
    resolve_candidate, prepare_analysis, compile_analysis, AnalysisDisposition, ScientificRequirement, ScientificInputRequired,
    ScientificInputRequirement, SemanticContextSource, SemanticRequestInputSource,
)
from . import preparation_state as records
from .session_state import digest
from agent.orchestration.scientific_inputs import ScientificDiagnostic


def _direct_source_capture(path):
    """Capture bytes without allowing disappearing files to escape the turn."""
    from agent.tools._file_identity import pins as file_entries
    source = dict(source_path=path)
    try:
        source['source_sha256'] = file_entries([path])[0]['sha256']
    except OSError:
        pass
    return source


def validate_direct_source(interactions, record, *, history=None):
    """Recheck the captured direct source at live preparation/admission only."""
    if record is None:
        return {}
    source = (record if 'task' in record else records.origin_record(interactions, record))['task']['sources']
    pins = [source] if source.get('source_path') and source.get('source_sha256') else []
    candidate_origin = (record if 'candidate' in record else next(
        (i.preparation for i in interactions if i.turn_id == record['candidate_origin']), {}))
    pins += list((candidate_origin or {}).get('source_pins', ()))
    for answer, _ in records.active_answers(interactions, record) if history is None else history:
        value = answer['value']
        if answer['kind']=='resource' and hasattr(value, 'get'):
            if value.get('component'):
                pins.append(dict(source_path=value['component']['path'],source_sha256=value['component']['sha256']))
            pins.extend(dict(source_path=pin['path'],source_sha256=pin['sha256'])
                for pin in value.get('qualified_resource', {}).get('files', ()))
    from agent.tools._file_identity import pins as file_entries
    from .local_resources import ResourceAdmissionError
    # An acquisition that could not capture a consumed file never gains byte
    # authority by observing that file later, including a lane in a path list.
    if any('source_sha256' not in pin for pin in pins):
        raise ResourceAdmissionError('LOCAL_RESOURCE_INTEGRITY_INVALID')
    pins = list({(pin['source_path'], pin['source_sha256']): pin for pin in pins}.values())
    try:
        unchanged = all(file_entries([pin['source_path']])[0]['sha256'] == pin['source_sha256'] for pin in pins)
    except OSError:
        unchanged = False
    if not unchanged:
        raise ResourceAdmissionError('LOCAL_RESOURCE_INTEGRITY_INVALID')
    return {pin['source_path']: pin['source_sha256'] for pin in pins}


def pending_plan(previous, interactions, registry, context=None):
    """Show the actual pending operations without exposing private source bindings."""
    from agent.orchestration.registry import scientific_products
    candidate = records.candidate_for(interactions, previous.preparation)
    if candidate is None:
        return {}
    candidate = records.amended_products(candidate, interactions, previous)
    handles = {item.binding:item.handle for item in context.items} if context else {}
    def operand(tool, source):
        row = dict(port=source.target_port)
        if isinstance(source, SemanticContextSource):
            row['handle'] = handles.get(source.binding)
        else:
            row.update({k:v for k,v in asdict(source).items() if k != 'target_port'})
            if 'input_name' in row:
                row['input_name'] = tool.source_label(source.target_port, row['input_name'])
        return row
    return dict(operations=[dict(step_id=s.step_id, tool=s.tool_name,
        choices=list(scientific_products(registry.get(s.tool_name))),
        sources=[operand(registry.get(s.tool_name), source) for source in s.sources], control_dependencies=s.control_dependencies)
        for s in candidate.steps], products=[asdict(p) for p in candidate.products],
        retain=candidate.retain)


def amend_task(state, interaction, record, change, pending):
    """Bind the semantic change to the same public choices as the pending question."""
    from .turn_decisions import IntentError, Execute, _shape
    from .dialogue_execution import _research_intent
    from agent.orchestration.semantic_compiler import PlannedProduct
    from .session_state import PRESENTATION_USES
    _shape(change, ('delivery','comparison','visualization','products','retain','omit','replan','withdraw'))
    withdrawn = change['withdraw']
    if (type(withdrawn) is not list or any(type(k) is not str or k not in pending.get('requirements', {})
                                          for k in withdrawn)):
        raise IntentError('invalid_reference')
    if (type(change['replan']) is not bool or any(type(change[k]) is not list for k in ('products','retain','omit'))
            or any(type(name) is not str for name in change['retain'] + change['omit'])):
        raise IntentError('invalid_decision')
    offers = {op['step_id']:op['choices'] for op in pending.get('operations', ())}
    names = [p['name'] for p in pending.get('products', ())]
    if not set(change['omit']) <= set(names).union(pending.get('retain', ())):
        raise IntentError('invalid_reference')
    try:
        for item in change['products']:
            _shape(item, ('name','step_id','product','use'))
            product = PlannedProduct(**dict(item, use=tuple(item['use'])))
            if product.product not in offers[product.step_id] or not set(product.use) <= set(PRESENTATION_USES):
                raise IntentError('invalid_reference')
        decision = Execute(pending['tool'], delivery=tuple(change['delivery'] or ()),
                           comparison=change['comparison'], visualization=change['visualization'])
    except (TypeError, ValueError, KeyError) as exc:
        raise IntentError('invalid_decision') from exc
    origin = next(i for i in state.interactions if i.turn_id == record['task_origin'])
    # A g handle is local to one snapshot. Store references in the task origin's vocabulary.
    mentioned = _research_intent(interaction, decision).get('references', ())
    if mentioned:
        from .dialogue_execution import rebind_references
        change = dict(change, references=mentioned)
        rebind_references(change, interaction, origin, state)
    if not set(change['retain']) <= {row['name'] for row in pending.get('retainable', ())}:
        raise IntentError('invalid_reference')
    return dict(record, amendment=change)


def _context(sessions, state, interaction, admitted):
    from .dialogue_execution import planning_task, _execution_objective
    current = replace(interaction, admitted=admitted)
    if 'selected_candidate' in admitted:
        # Qualify guidance against the captured Session before treating it as admitted.
        from .guidance_selection import execution_context, planning_intent
        context, subjects = execution_context(sessions, state, current, admitted)
    state = replace(state, interactions=tuple(current if i.turn_id == current.turn_id else i
                                               for i in state.interactions))
    objective = _execution_objective(current, state.interactions)
    if 'selected_candidate' in admitted:
        if not current.preparation:
            objective = planning_intent(state, current, admitted, subjects)
        context = replace(context, task=planning_task(current, state, sessions._application.registry))
    else:
        context, _ = sessions.execution_context_for_interaction(state.session_id, current.turn_id, state=state)
        context = context or ActivePlanningContext(state.session_id,
            interaction.base_revision_id, interaction.base_generation, ())
    from .dialogue_execution import product_context
    return state, current, replace(context, task=product_context(current, context), parameter_utterance=objective)


def _bind_selected_files(candidate, group, registry):
    """Use the plan's explicit handles with the same binder as preassigned roles."""
    from .local_resources import resolve_group_roles
    roles = [dict(tool=step.tool_name, port=s.target_port, source=s.input_name)
             for step in candidate.steps for s in step.sources
             if isinstance(s, SemanticRequestInputSource) and s.input_name.startswith('source.')]
    if not roles:
        return candidate, None
    values, resolved = resolve_group_roles(group, roles, registry)
    bound = replace(group, roles=roles, execution_inputs=values)
    selectors = {(r['tool'], r['port'], r['source']): spec.selector
                 for r, spec in resolved
                 if not registry.get(r['tool']).input_ports[r['port']].minimum_items}
    if selectors:
        def resolve(step, source):
            if isinstance(source, SemanticRequestInputSource):
                name = selectors.get((step.tool_name, source.target_port, source.input_name))
                if name:
                    return replace(source, input_name=name)
            return source
        candidate = replace(candidate, steps=tuple(replace(step,
            sources=tuple(resolve(step, s) for s in step.sources)) for step in candidate.steps))
    return candidate, bound


def _bind_candidate_history(analysis, registry, context):
    operations = {op.step_id: op for op in analysis.operations}
    steps = []
    for step in analysis.candidate.steps:
        # Freeze the actual operands, including corrections and deliberately
        # unresolved ports. A proposed handle is never a continuation receipt.
        arguments = operations[step.step_id].arguments
        tool = registry.get(step.tool_name)
        ordered = {port.name: iter(arguments.get(field, ())) for field, port in tool.ordered_arguments.items()}
        sources = []
        for source in step.sources:
            if source.target_port in ordered:
                value = next(ordered[source.target_port])
                if isinstance(value, PriorOutputRef):
                    source = SemanticContextSource(source.target_port, binding=value.binding)
            elif isinstance(source, SemanticContextSource):
                continue
            sources.append(source)
        for port in tool.input_ports.values():
            value = arguments.get(port.members[0].field_name)
            if isinstance(value, PriorOutputRef):
                sources.append(SemanticContextSource(port.name, binding=value.binding))
        steps.append(replace(step, sources=tuple(sources)))
    return replace(analysis.candidate, steps=tuple(steps))


def _owner_requirements(candidate_id, step_id, tool, arguments, exc):
    ports = {port.name: port for port in tool.semantic_planning.consumer_ports}
    for requirement in exc.requirements:
        if (requirement.port not in ports or requirement.argument not in
                {member.field_name for member in ports[requirement.port].members}):
            raise ValueError('Scientific input owner reported an unregistered operand.')
    return [dict(ScientificRequirement(candidate_id, step_id, tool.name,
            arguments.get('function_name'), requirement.port, requirement.argument,
            requirement.kind, member=requirement.member, choices=requirement.choices,
            dependencies=tuple(step_id + ':' + key for key in requirement.dependencies)).to_dict(),
        applicability=_serialize(requirement.applicability), offers=_serialize(requirement.offers),
        messages=list(requirement.messages), waiting_on=requirement.waiting_on) for requirement in exc.requirements]


def scoped_source_admission(admitted, intake_owner, captured_source, paths):
    """Bind source declarations only through the selected Registry lineage."""
    scoped = dict(admitted)
    applies = True
    if intake_owner in {'fastq','bam','fragments','annotation'}:
        declared_paths = {member['source_path'] for member in
                          records.declaration_members(admitted, intake_owner, captured_source)}
        if not declared_paths and captured_source.get('source_path'):
            declared_paths.add(captured_source['source_path'])
        if not declared_paths:
            declared_paths.update(accepted_source_identity(_serialize(binding))
                                  for binding in captured_source.get('accepted_results', ()))
        applies = bool(set(paths) & declared_paths)
        if not applies:
            for key in tuple(scoped):
                if key == intake_owner or key.startswith(intake_owner + '_') or key.startswith('downstream_annotation') or key == 'raw_resource_choice':
                    scoped.pop(key, None)
    return scoped, applies


def _field_object(tool, port, arguments, selected, registry, store, *, retained_obs=False):
    from .source_observations import existing_object, observation_source
    source = arguments.get(port.members[0].field_name)
    # Project inherited observations only. Future embeddings and prediction
    # columns still require the actual upstream publication.
    if isinstance(source, StepOutputRef) and source.output_key == 'analysis_path':
        producer, values = selected.get(source.step_id, (None, {}))
        if ((producer == 'extract_cell_embeddings' and tool.name in
                ('compare_cross_species_cells', 'transfer_cross_species_cell_labels'))
                or (producer in ('integrate_reference_data','infer_reference_embeddings') and tool.name == 'evaluate_reference_integration')
                or (producer == 'map_query_data' and retained_obs and tool.name == 'evaluate_cell_predictions')):
            source = values.get('input_path')
    observed = observation_source(source, selected, registry, store=store)
    overwritten = set()
    if retained_obs and observed is None:
        from agent.tools.analysis.cell_result import grouping_key
        from .source_observations import count_preserving_sources
        for upstream in count_preserving_sources(source, selected, registry):
            observed = existing_object(upstream, selected, registry, store=store)
            if observed is not None or not isinstance(upstream, StepOutputRef):
                break
            producer, values = selected.get(upstream.step_id, (None, {}))
            if producer is not None and values.get('function_name') is not None:
                overwritten.add(grouping_key(producer.removeprefix('run_'), values['function_name'],
                                             values.get('kwargs', {})))
    return observed, overwritten


def _matches_observation_input(source, observed):
    if source is None or observed is None:
        return False
    path, sha, binding = source
    return path == observed.path and (observed.sha256 == sha if sha is not None else
                                     binding is not None and binding == observed.accepted_binding)


def source_field_path(tool, argument, arguments, selected, registry=None, *, store=None):
    spec = tool.required_arguments.get(argument, tool.optional_arguments.get(argument))
    if spec is None or spec.planning is None or spec.planning.observation_source is None:
        return None
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == spec.planning.observation_source)
    # Existing object resolution retains accepted publication authority. Future
    # outputs remain symbolic except the registered byte-transparent adapter.
    value, _ = _field_object(tool, port, arguments, selected,
        registry or __import__('agent.orchestration.registry', fromlist=['build_default_tool_registry']).build_default_tool_registry(), store)
    return None if value is None else value.path


def source_field_offers(registry, interaction, preceding, tool, argument, arguments, selected, *, store=None,
                        applicable_fields=(), excluded=()):
    """Project real captured fields for one exact consumer's dataset port.

    Text declarations and UI offers share source_field_inputs. This projection
    adds question/consumer identities, without choosing a scientific grouping.
    """
    from .dialogue_execution import captured_input_group
    from .local_resources import source_field_inputs
    spec = tool.required_arguments.get(argument, tool.optional_arguments.get(argument))
    if spec is None or spec.planning is None or spec.planning.observation_source is None:
        return []
    binding = captured_input_group(interaction, preceding)
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == spec.planning.observation_source)
    observed, overwritten = _field_object(tool, port, arguments, selected, registry, store,
                                           retained_obs=spec.planning.observation_axis == 'obs')
    if observed is None:
        return []
    axis = spec.planning.observation_axis
    sources = []
    if binding is not None and port.request_sources and not observed.filters and not overwritten:
        for index, member in enumerate(binding.members):
            if member['source_path'] != observed.path or member['source_sha256'] != observed.sha256:
                continue
            role = dict(tool=tool.name, port=port.name, source='source.' + str(index))
            identity = dict(role, argument=argument, axis=axis, resource_id=member['resource_id'],
                            source_sha256=observed.sha256)
            fields = source_field_inputs(registry, binding, (role,),
                interaction.snapshot.get('dialogue', {}).get('source_fields', ())).get((tool.name, argument), ())
            sources.append((identity, fields))
    if not sources:
        sources.append((dict(tool=tool.name, argument=argument, port=port.name, axis=axis, **observed.identity()), ()))
    offers = []
    for identity, fields in sources:
        if not fields:
            fields = observed.fields(axis, include_numeric=axis == 'obs')
        eligible = (name for name in fields if name not in excluded and name not in overwritten
                    and (not applicable_fields or name in applicable_fields))
        offers.extend(dict(handle='field.' + digest(dict(identity, value=name)),
                           label=axis + '.' + name, argument=argument, value=name, source_field=identity,
                           component=dict(path=observed.path, sha256=observed.sha256))
                      for name in eligible)
    return offers


def _category_source(tool, parent, arguments, selected, registry, store):
    plan = (tool.required_arguments.get(parent) or tool.optional_arguments[parent]).planning
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == plan.observation_source)
    observed, overwritten = _field_object(tool, port, arguments, selected, registry, store, retained_obs=True)
    field = arguments.get(parent)
    if not observed or not isinstance(field, str) or field in overwritten:
        return None, None, port.members[0].field_name
    return observed, dict(parent=parent, port=port.name, axis=plan.observation_axis, field=field,
                          identity=digest(observed.identity())), port.members[0].field_name


def _field_presentation(tool, argument, offers, store, registry, *, owner_counts=None):
    from .source_observations import observed_category_counts

    spec = tool.required_arguments.get(argument, tool.optional_arguments.get(argument))
    if spec is None or spec.planning is None or spec.planning.observation_source is None:
        return None
    planning = spec.planning
    role = planning.provenance_role
    result = dict(axis=planning.observation_axis, reference=role in ('reference', 'ground_truth'))
    if not offers or planning.observation_axis != 'obs':
        return result
    source = offers[0]['source_field']
    pin = offers[0]['component']
    fields = [option['value'] for option in offers]
    if 'subset_sha256' in source and not owner_counts:
        # Do not display counts for the unfiltered ancestor.
        return result
    result['counts'] = (observed_category_counts(pin['path'], pin['sha256'], fields)
                        if not owner_counts else {field: owner_counts[field]['observed_categories']
                                                  for field in fields if field in owner_counts})
    if result['reference'] and (binding := source.get('accepted_binding')):
        from .result_reading import observation_choices
        observed = {row['field'] for row in observation_choices(store, registry,
            binding['run_id'], binding['step_id'])
            if row['role'] in ('reference', 'ground_truth') and row['field'] in result['counts']}
        if len(observed) == 1:
            result['previous_reference'] = observed.pop()
    return result


def prepare(sessions, state, interaction, admitted, *, record=None, intake_needs=None, intake_owner=None):
    """Return a strictly preflighted plan or a persisted non-executable question."""
    from .turns import _update
    from .shared_resources import scientific_resource_scope
    from agent.orchestration.prior_outputs import prior_output_store
    from agent.orchestration.planner import PlannerError
    from .interactive_schemas import ClientError
    admitted = {k: v for k, v in admitted.items() if k not in {'choices', 'resource_options'}}
    def invalid_source(record):
        from .local_resources import ResourceAdmissionError
        failure = ResourceAdmissionError('LOCAL_RESOURCE_INTEGRITY_INVALID')
        error = ClientError(failure.code, str(failure))
        result = records.question(record, interaction, (), status='INVALID',
            diagnostics=(dict(code=error.code),))
        _update(sessions, interaction.turn_id, preparation=record)
        return dict(admitted, preparation_result=result), None, error, None

    app = sessions._application
    record = record or interaction.preparation
    if intake_owner is not None and record is None:
        sources = admitted.get(intake_owner + '_sources') or admitted.get('registered_input') or admitted.get('inputs', {})
        if not admitted.get('registered_input') and isinstance(admitted.get('inputs', {}).get('input_path'), str):
            sources = _direct_source_capture(admitted['inputs']['input_path'])
        if admitted.get('input_results') or admitted.get('context') == 'current':
            accepted, locators = sessions.execution_context_for_interaction(
                state.session_id, interaction.turn_id, admitted=admitted, state=state)
            if accepted is not None:
                from agent.orchestration.prior_outputs import source_port
                datasets = [item for item in accepted.items if any(m.name == 'dataset' for m in
                    source_port(app.registry, item.binding.tool_name, item.binding.source_port).members)]
                # A result's additional lineage offers do not dilute an exact displayed dataset.
                datasets = [item for item in datasets if locators.get(item.handle)] or datasets
                sources = dict(sources, accepted_results=[datasets[0].binding.to_dict()] if len(datasets) == 1 else [])
        record = records.start(state.session_id, interaction, interaction.utterance,
            sources=sources, context=dict(intake_owner=intake_owner))
        if sources.get('source_path') and not sources.get('source_sha256'):
            return invalid_source(record)
    if intake_needs:
        if record is None:
            raise ValueError('Scientific intake needs a canonical task.')
        result = records.question(record, interaction, intake_needs)
        _update(sessions, interaction.turn_id, preparation=record,
                admitted=dict(admitted, preparation_result=result), status='clarification')
        return dict(admitted, preparation_result=result), None, None, None
    if admitted.get('kind') == 'request_resources':
        if record is None:
            record = records.start(state.session_id, interaction, interaction.utterance,
                sources=admitted.get('registered_input', admitted.get('inputs', {})), context=dict(intake_owner='resources'))
        origin = (interaction if record['task_origin'] == interaction.turn_id else
                  next(i for i in state.interactions if i.turn_id == record['task_origin']))
        requirements = resource_requirements(sessions, origin, admitted)
        result = records.question(record, interaction, requirements)
        _update(sessions, interaction.turn_id, preparation=record,
                admitted=dict(admitted, preparation_result=result), status='clarification')
        return dict(admitted, preparation_result=result), None, None, None
    if admitted.get('kind') == 'request_roles':
        if record is None:
            record = records.start(state.session_id, interaction, interaction.utterance,
                sources=admitted['registered_input'], context=dict(intake_owner='roles'))
        requirements = role_requirements(admitted, app.registry)
        result = records.question(record, interaction, requirements)
        _update(sessions, interaction.turn_id, preparation=record,
                admitted=dict(admitted, preparation_result=result), status='clarification')
        return dict(admitted, preparation_result=result), None, None, None
    if record is not None:
        interaction = replace(interaction, preparation=record)
    state, current, context = _context(sessions, state, interaction, admitted)
    objective = context.parameter_utterance
    request = AgentRequest(admitted['request_id'], objective, admitted['inputs'])
    prepared, _ = app._prepare_request(request)
    reference_owner = getattr(sessions, '_reference_resources', None)
    record = interaction.preparation
    candidate = None if record is None else records.candidate_for(state.interactions, record)
    earlier_selection = {}
    replan = candidate is not None and record.get('amendment', {}).get('replan') and 'candidate' not in record
    if replan:
        context = replace(context, task=dict(context.task,
            previous_plan=pending_plan(current, state.interactions, app.registry, context)))
    if candidate is not None:
        candidate_origin = next(i for i in state.interactions if i.turn_id == record['candidate_origin'])
        selection = (candidate_origin.admitted or {}).get('scientific_selection', {})
        accepted = {PriorOutputBinding(**ref['accepted']) for refs in selection.values()
                    for ref in refs if set(ref) == {'accepted'}}
        historical = {source.binding for step in candidate.steps for source in step.sources
                      if isinstance(source, SemanticContextSource)}
        if None in historical or not accepted <= historical:
            # Older candidates stored handles and inferred sources in their
            # original capture. Replay that capture and check its receipts.
            _, _, captured = _context(sessions, state, candidate_origin, candidate_origin.admitted)
            context = replace(captured, task=context.task)
            earlier_selection = selection
    from .dialogue_execution import captured_input_group
    from .scientific_context import ScientificContext
    source_group = captured_input_group(current, state.interactions)
    if 'roles' in admitted and not admitted['roles'] and source_group:
        from .local_resources import group_sources
        # The captured group can also contain unrelated Session history.
        received = (current.submission or {}).get('registered_input', {})
        selected = {m['resource_id'] for m in received.get('members', ())}
        if selected:
            context = replace(context, task=dict(context.task,
                selected_sources=group_sources(source_group, selected)))
    view = ScientificContext.for_task(sessions, state, current, context, admitted, source_group)
    selected_source_pins = {}
    port_offers = {}
    history = () if record is None else records.active_answers(state.interactions, record)
    from .local_resources import ResourceAdmissionError

    from .result_reading import observation_input
    from .source_observations import existing_object

    retained_observations = [row for row in admitted.get('retained_parameters', ()) if 'observation' in row]

    def resolve_ports(tool, port, arguments, *, step_id, required):
        answer = answers_by_step.get(step_id, {}).get(port.members[0].field_name)
        if answer is not None and 'accepted_binding' not in answer:
            answer = None
        optional_current = (port.name == 'model' and admitted.get('context') == 'current'
                            and arguments.get('model_resource_id') is None
                            and all(p.name != 'model' for p in tool.semantic_planning.producer_ports))
        choices = None
        if (answer is None and admitted.get('context') == 'current' and retained_observations
                and sum(step.tool_name == tool.name for step in candidate.steps) == 1):
            # Retained field references can disambiguate the consumed source, even
            # when the previous operation used one accepted file on two ports.
            sources = []
            for row in retained_observations:
                choice = row['observation']
                if row['tool'] != tool.name or 'revision_id' in choice:
                    continue
                name = row['observation_argument']
                spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
                if spec.planning.observation_source == port.name:
                    source = observation_input(app.run_store, app.registry, choice,
                                               axis=spec.planning.observation_axis)
                    if source is not None:
                        sources.append(source)
            if sources:
                matches = []
                choices = view.choices(tool, port, arguments, needs=required)
                for _, values, offer, _ in choices:
                    observed = existing_object(values[port.members[0].field_name], {}, app.registry,
                                               store=app.run_store)
                    if all(_matches_observation_input(source, observed) for source in sources):
                        matches.append(offer)
                if len(matches) == 1:
                    answer = matches[0]
        if not required and not optional_current and answer is None:
            return {}
        values, offers = view.bind(tool, port, arguments, answer, needs=required, choices=choices)
        if not required and not values and not offers:
            return {}
        if offers or port.name in tool.selected_scientific_contract(arguments).parameters.get('reference_lineage', {}):
            port_offers[step_id, port.name] = offers
        for value in values.values():
            member = next((member for member in view.members if member['source_path'] == value), None)
            if member is not None:
                selected_source_pins[value] = dict(source_path=value, source_sha256=member['source_sha256'])
        return values

    from agent.orchestration.prior_outputs import session_runs
    from .structured_parameters import prepared_values, scalar_bindings
    previous_candidate, previous_answers = candidate, history
    selected_group = None
    bindings, answers_by_step = {}, {}

    def analyze(request, proposal, registry):
        # A repair can replace the proposal. Always start from the confirmed
        # history, never the subset inherited by an unsuccessful attempt.
        nonlocal candidate, context, history, answers_by_step, bindings, selected_group
        if context.task.get('selected_sources'):
            proposal, selected_group = _bind_selected_files(proposal, source_group, registry)
            if selected_group:
                request = replace(request, inputs=dict(request.inputs, **selected_group.execution_inputs))
        candidate = proposal
        port_offers.clear()
        selected_source_pins.clear()
        if replan:
            history = records.inherited_answers(previous_candidate, proposal, previous_answers, context)
            values = prepared_values(records.binding_answers(history), registry)
            context = replace(context, task=dict(context.task, prepared_parameter_values=values))
        answers_by_step = records.resource_bindings(state.interactions, record, history=history)
        bindings = scalar_bindings(context.task.get('prepared_parameter_values', ()), history)
        with planning_context(context):
            return resolve_candidate(request, proposal, registry, bindings=bindings,
                                     resolve_ports=resolve_ports)

    with (scientific_resource_scope(None if reference_owner is None else reference_owner.library),
          prior_output_store(app.run_store), session_runs(t.run_id for t in state.turns if t.run_id)):
        if candidate is None or replan:
            planner = app.runtime.planner
            if not callable(getattr(planner, 'acquire_candidate', None)):
                raise ValueError('Research preparation requires a wire-v4 candidate planner.')
            try:
                with planning_context(context):
                    acquired = planner.acquire_candidate(prepared, app.registry, analyze=analyze)
            except PlannerError as exc:
                from .session_store import TRANSIENT_PROVIDER_ERRORS
                if record is not None and exc.code in TRANSIENT_PROVIDER_ERRORS:
                    _update(sessions, interaction.turn_id, preparation=record)
                return admitted, None, ClientError(exc.code, str(exc)), None
            analysis = acquired.attempt.analysis
            candidate = analysis.candidate
            if analysis.disposition is not AnalysisDisposition.INVALID:
                if selected_group:
                    admitted = dict(admitted, roles=_serialize(selected_group.roles),
                        registered_input=selected_group.attribution(),
                        inputs=dict(admitted['inputs'], **_serialize(selected_group.execution_inputs)))
                    current = replace(current, admitted=admitted)
                candidate = _bind_candidate_history(analysis, app.registry, context)
                # An offered handle may have been displaced by an exact input role.
                # Resolve again only if that changed which answers apply.
                if replan and records.inherited_answers(previous_candidate, candidate, previous_answers) != history:
                    analysis = analyze(prepared, candidate, app.registry)
                else:
                    analysis = replace(analysis, candidate=candidate)
            contract_identity = acquired.attempt.context.catalog_fingerprint
            if record is None:
                sources = admitted.get('registered_input') or admitted.get('inputs', {})
                if not admitted.get('registered_input') and isinstance(admitted.get('inputs', {}).get('input_path'), str):
                    sources = _direct_source_capture(admitted['inputs']['input_path'])
                record = records.start(sessions._interaction_session_id, interaction, objective,
                    candidate=candidate, contract_identity=contract_identity,
                    sources=sources)
                if sources.get('source_path') and not sources.get('source_sha256'):
                    return invalid_source(record)
            else:
                from agent.orchestration.semantic_compiler import candidate_record, candidate_identity
                record = dict(record, candidate=candidate_record(candidate), candidate_id=candidate_identity(candidate),
                              candidate_origin=interaction.turn_id, contract_identity=contract_identity)
            # The compiler identifies consumed direct paths. Offered attachments
            # and symbolic accepted outputs are not additional consumed files.
            from pathlib import Path
            captured = (record if 'task' in record else records.origin_record(state.interactions, record))['task']['sources']
            registered = admitted.get('registered_input') or {}
            known = [captured, *captured.get('members', ()), registered, *registered.get('members', ()),
                     *selected_source_pins.values()]
            origin = interaction if record['task_origin'] == interaction.turn_id else next(
                i for i in state.interactions if i.turn_id == record['task_origin'])
            received = origin.submission or {}
            paths = {pin['source_path'] for pin in known if pin.get('source_path')}
            if not received.get('registered_input'):
                from collections.abc import Mapping
                def leaves(value):
                    if isinstance(value, str):
                        return {value}
                    children = value.values() if isinstance(value, Mapping) else value if isinstance(value, (list, tuple)) else ()
                    return set().union(*(leaves(v) for v in children)) if children else set()
                paths.update(leaves(received.get('execution_inputs', {})))
            consumed = set() if analysis.disposition is AnalysisDisposition.INVALID else {
                path for op in analysis.operations
                for path in records.operation_sources(op.step_id, analysis.operations, app.registry)}
            # Auto-bound references/models retain their resource owner's closure.
            # Pin only actual consumed user sources, including secondary inputs.
            paths = sorted(paths & consumed)
            if replan:
                known.extend(candidate_origin.preparation.get('source_pins', ()))
            record['source_pins'] = []
            for path in paths:
                # Directory/research-object closures retain their native owner.
                if Path(path).is_dir():
                    continue
                hashes = {pin['source_sha256'] for pin in known
                    if pin.get('source_path') == path and pin.get('source_sha256')}
                hashes.update(admitted['inputs'][key.removesuffix('_path') + '_sha256']
                    for key, value in admitted['inputs'].items() if key.endswith('_path') and value == path
                    and key.removesuffix('_path') + '_sha256' in admitted['inputs'])
                if len(hashes) > 1:
                    raise ValueError('Consumed source has conflicting captured byte identities.')
                pin = dict(source_path=path, source_sha256=next(iter(hashes))) if hashes else _direct_source_capture(path)
                record['source_pins'].append(pin)
            if any('source_sha256' not in pin for pin in record['source_pins']):
                return invalid_source(record)
            _update(sessions, interaction.turn_id, preparation=record)
        else:
            analysis = analyze(prepared, candidate, app.registry)
        try:
            verified = validate_direct_source(state.interactions, record, history=history)
            from agent.tools._file_identity import checked_file
            for pin in selected_source_pins.values():
                if verified.get(pin['source_path']) != pin['source_sha256']:
                    checked_file(pin['source_path'], pin['source_sha256'])
        except (ResourceAdmissionError, OSError, ValueError):
            return invalid_source(record)
        # Parsed invalidity always wins; no scientific owner or prompt hides it.
        owner_requirements, bindings_receipt = [], []
        if analysis.disposition is not AnalysisDisposition.INVALID:
            from .native_raw_handoff import coordinates
            reviewed = {(a['step_id'], a['argument']) for a, req in history
                        if req.get('applicability', {}).get('training_review')}
            scoped_resources = answers_by_step
            source_scopes = {op.step_id: set(records.operation_sources(op.step_id, analysis.operations,
                             app.registry, lineage=True)) for op in analysis.operations}
            coordinate_fields = ('species', 'assembly', 'tissue_context')
            declarations = [(source_scopes[op.step_id], {key: op.arguments.get(key)
                             for key in coordinate_fields}) for op in analysis.operations
                            if any(op.arguments.get(key) is not None for key in coordinate_fields)]
            coordinate_choices = [(answer, requirement) for answer, requirement in history
                                  if answer['kind'] == 'resource' and answer['value'].get('coordinates')]
            task = (record if 'task' in record else records.origin_record(state.interactions, record))['task']
            intake_owner = task['context'].get('intake_owner')
            captured_source = task['sources']
            explicit = context.task.get('parameter_overrides', ())
            receipts = view.preparation_receipts(
                analysis.operations, explicit, bindings, scoped_resources)
            # An answer belongs to one step and member, even if another
            # operation happens to consume the same publication.
            changed_answer = any(
                not isinstance(value := op.arguments.get(name), PriorOutputRef)
                or value.binding.to_dict() != answer['accepted_binding']
                for op in analysis.operations for name, answer in scoped_resources.get(op.step_id, {}).items()
                if 'accepted_binding' in answer)
            if changed_answer or any(ref not in receipts['scientific_selection'].get(port, ())
                   for port, refs in earlier_selection.items() for ref in refs if set(ref) == {'accepted'}):
                result = records.question(record, interaction, (), status='INVALID',
                    diagnostics=(dict(code='PRIOR_OUTPUT_INVALID'),))
                return dict(admitted, preparation_result=result), None, ClientError(
                    'PRIOR_OUTPUT_INVALID', 'The original accepted input is unavailable or changed.'), None
            admitted = dict(admitted, **receipts)
            from . import pt_preparation
            from agent.tools.analysis.cell_representation import PT_DECLARATIONS
            initial = {op.step_id: op for op in analysis.operations}
            supervision = {}
            candidate = records.amended_products(candidate, state.interactions, replace(current, preparation=record))
            products = {p.step_id for p in candidate.products}
            replacements = pt_preparation.unrequested_subset(analysis.operations, explicit, admitted)
            bypassed = {producer for producer, _ in replacements.values()
                        if not pt_preparation.independently_needed(producer, analysis.operations, replacements, products)}
            observation_reuse = {}
            for row in retained_observations:
                matches = [op.step_id for op in analysis.operations if op.tool_name == row['tool']]
                if len(matches) == 1:
                    observation_reuse.setdefault(matches[0], []).append(row)
            def resolve(tool, arguments, selected, *, step_id):
                original = dict(arguments)
                if step_id in bypassed:
                    return original
                arguments.update(admitted.get('uploaded_reference_bindings', {}).get(step_id, {}))
                selected_resources = scoped_resources.get(step_id, {})
                paths = source_scopes[step_id]
                if tool.name == 'annotate_scATAC_cell_types':
                    from .annotation_preparation import selected_grouped_source
                    source = selected_grouped_source(sessions, admitted, captured_source, arguments)
                    if source is not None:
                        arguments = dict(arguments, input_path=source)
                        paths = {accepted_source_identity(source.binding)}
                scoped, _ = scoped_source_admission(admitted, intake_owner, captured_source, paths)
                raw = scoped.get(str(intake_owner) + '_context', {})
                if raw.get('adapter') != 'native-inputs.v1':
                    raw = {}
                ids = raw.get('selected') or ()
                if isinstance(ids, str):
                    ids = (ids,)
                selected_coordinates = coordinates([raw['catalog'].get(key) for key in ids])
                matched = []
                own = {}
                references = {}
                for answer, requirement in coordinate_choices:
                    if paths and paths == source_scopes.get(answer['step_id']):
                        value = answer['value']
                        matched.append(value['coordinates'])
                        references.setdefault(requirement['port'], set()).add(value['handle'].removeprefix('resource.'))
                        if step_id == answer['step_id']:
                            own.update(value['coordinates'])
                primary = arguments.get('input_path')
                dataset = next((port for port in tool.semantic_planning.consumer_ports
                                if any(m.field_name == 'input_path' for m in port.members)), None)
                established = view.source_facts(primary, selected, port=dataset, tool_name=tool.name)
                scoped['primary_source'] = primary
                scoped['primary_facts'] = established
                scoped['source_coordinates'] = {k: established[k] for k in coordinate_fields if k in established} | coordinates(matched) | own | selected_coordinates | coordinates(
                    [row for scope, row in declarations if paths and paths == scope]) | {
                    key: raw[key] for key in ('species', 'assembly') if raw.get(key) is not None}
                anatomy = scoped.get(str(intake_owner), {}).get('tissue_context')
                if raw and anatomy is not None:
                    declared_paths = {member['source_path'] for member in
                                      records.declaration_members(admitted, intake_owner, captured_source)}
                    if paths == declared_paths:
                        scoped['source_coordinates']['tissue_context'] = anatomy
                scoped['coordinate_resources'] = {port: next(iter(ids)) for port, ids in references.items()
                                                  if len(ids) == 1}
                scoped['coordinate_answers'] = tuple(answer['argument'] for answer, requirement in history
                    if answer['step_id'] == step_id and answer['kind'] == 'scalar'
                    and requirement.get('applicability', {}).get('coordinate_conflict'))
                try:
                    from pathlib import Path
                    from agent.tools.analysis.categorical import has_field
                    if step_id in replacements:
                        arguments['input_path'] = selected[replacements[step_id][0]][1]['input_path']
                    elif tool.name == pt_preparation.PT_TRAIN:
                        if isinstance(primary, StepOutputRef) and any(
                                r['step_id'] == primary.step_id for r in owner_requirements):
                            return original  # Resolve the upstream population question first.
                    for row in observation_reuse.get(step_id, ()):
                        name, choice = row['observation_argument'], row['observation']
                        if name in arguments:
                            continue
                        spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
                        port = next(p for p in tool.semantic_planning.consumer_ports
                                    if p.name == spec.planning.observation_source)
                        observed, overwritten = _field_object(tool, port, arguments, selected, app.registry,
                                                               app.run_store, retained_obs=True)
                        binding = None if observed is None else observed.accepted_binding
                        if 'revision_id' in choice:
                            if binding is None:
                                continue
                            scoped_revision = next(r for r in state.revisions if r.revision_id == choice['revision_id'])
                            producer = app.registry.get(binding.tool_name)
                            member = producer.collection_member(binding.source_port)
                            exact = any(output.name == choice['output_name']
                                and (output.run_id, output.step_id, output.accepted_step_sha256) ==
                                (binding.run_id, binding.step_id, choice['accepted_step_sha256'])
                                and (member is None or output.output_key == member.members[0].field_name)
                                for output in scoped_revision.outputs)
                        else:
                            source = observation_input(app.run_store, app.registry, choice,
                                                       axis=spec.planning.observation_axis)
                            exact = _matches_observation_input(source, observed)
                            if not exact and binding and spec.planning.observation_axis == 'obs':
                                # A reference used by an accepted native step can survive
                                # in its downstream matrix, unless a step rewrote it.
                                from .result_reading import analysis_lineage
                                for run_id, step, _ in analysis_lineage(app.run_store, binding.run_id,
                                                                       binding.step_id, cell_axis=True):
                                    if (not step.tool_name.startswith('run_')
                                            or 'obs.' + choice['field'] in step.result.get('result_slots', ())):
                                        break
                                    if (run_id, step.step_id) == (choice['run_id'], choice['step_id']):
                                        exact = source is not None and source[0] == step.resolved_arguments['input_path']
                                        break
                        if (exact and choice['field'] not in overwritten
                                and has_field(observed.path, choice['field'], axis=spec.planning.observation_axis)):
                            arguments[name] = choice['field']
                    for name, spec in (*tool.required_arguments.items(), *tool.optional_arguments.items()):
                        plan = spec.planning
                        if name not in arguments and plan is not None and plan.observation_source:
                            port = next(p for p in tool.semantic_planning.consumer_ports if p.name == plan.observation_source)
                            operand = arguments.get(port.members[0].field_name)
                            field = view.retained_field(operand, port, tool, plan, selected)
                            if field is not None:
                                observed, overwritten = _field_object(tool, port, arguments, selected, app.registry,
                                                                      app.run_store, retained_obs=True)
                                if observed is not None and field not in overwritten and has_field(observed.path, field, axis=plan.observation_axis):
                                    arguments[name] = field
                                    continue
                        if name not in arguments or spec.planning is None or spec.planning.observation_source is None:
                            continue
                        # The metadata owner validates lists and fields on a different requested axis.
                        if (not isinstance(arguments[name], str)
                                or arguments.get('axis', plan.observation_axis) != plan.observation_axis):
                            continue
                        if 'source_field' in selected_resources.get(name, {}):
                            continue
                        source = source_field_path(tool, name, arguments, selected, app.registry)
                        if isinstance(source, (str, Path)) and not has_field(source, arguments[name], axis=spec.planning.observation_axis):
                            raise ScientificInputRequired(ScientificInputRequirement(
                                next(p.name for p in tool.semantic_planning.consumer_ports if any(m.field_name == name for m in p.members)),
                                name, dependencies=('source:bytes',), messages=('The selected field is absent from the required source axis. Select an actual field for this consumer.',)))
                    for name, answer in selected_resources.items():
                        if 'source_field' not in answer:
                            continue
                        spec = tool.required_arguments.get(name) or tool.optional_arguments[name]
                        axis = spec.planning.observation_axis
                        port = next(p for p in tool.semantic_planning.consumer_ports if p.name == spec.planning.observation_source)
                        observed, overwritten = _field_object(tool, port, arguments, selected, app.registry,
                                                              app.run_store, retained_obs=axis == 'obs')
                        identity = answer['source_field']
                        if (not observed or answer['value'] in overwritten or arguments.get(name) != answer['value']
                                or (identity['tool'], identity['argument'], identity['axis'], identity['port']) !=
                                   (tool.name, name, axis, port.name)
                                or answer['component'] != dict(path=observed.path, sha256=observed.sha256)
                                or identity.get('subset_sha256') != observed.identity().get('subset_sha256')
                                or identity.get('accepted_binding') != observed.identity().get('accepted_binding')
                                or not has_field(observed.path, answer['value'], axis=axis)):
                            raise ValueError('Selected source field no longer matches its exact consumer, axis or source.')
                    if tool.name == pt_preparation.PT_TRAIN and step_id not in replacements:
                        answered = next(((a['value'], req) for a, req in history if a['step_id'] == step_id
                                         and req.get('applicability', {}).get('pt_exclusion')), None)
                        choice = pt_preparation.reference_choice(arguments, selected, answered, app.registry)
                        if choice:
                            producer, remaining, names = choice
                            replacements[step_id] = (producer, remaining)
                            if remaining:
                                # The PT owner needs the confirmed population for its checks.
                                # Only apply_choice updates the producer after checking shared consumers.
                                name, parent = selected[producer]
                                selected = {**selected, producer: (name, dict(parent, filters=remaining))}
                            if 'held_out_genes' in arguments:
                                scoped['pt_exclusions'] = names
                            else:
                                arguments['held_out_genes'] = names
                    for answer, requirement in history:
                        category = requirement.get('applicability', {}).get('category_source')
                        if category and answer['step_id'] == step_id:
                            _, actual, _ = _category_source(tool, category['parent'], arguments, selected,
                                                         app.registry, app.run_store)
                            if category != actual:
                                raise ScientificDiagnostic('PREPARATION_CONTEXT_CHANGED',
                                    'The source or field of a selected category changed.')
                    scoped['scientific_context'] = view
                    scoped['source_group'] = source_group
                    scoped['operation_answers'] = scoped_resources
                    scoped['training_reviewed'] = any(step_id == step for step, _ in reviewed)
                    from agent.orchestration.scientific_inputs import OperationPreparationContext, validate_input_properties
                    owner_context = OperationPreparationContext(tool, step_id, app.registry, selected, scoped,
                        selected_resources, bindings_receipt, sessions, current, record)
                    if tool.preparation_owner is not None:
                        arguments = tool.preparation_owner(arguments, owner_context)
                        if tool.name == pt_preparation.PT_TRAIN and 'training_genes' in arguments:
                            supervision[step_id] = _serialize(arguments['training_genes'])
                    validate_input_properties(arguments, owner_context)
                except ScientificInputRequired as exc:
                    owner_requirements.extend(_owner_requirements(analysis.candidate_id, step_id, tool, original, exc))
                    arguments = original if exc.bindings is None else exc.bindings
                if step_id in replacements:
                    # The compiler still checks the captured channel. Apply the
                    # authorized source substitution to its analyzed graph below.
                    arguments['input_path'] = original['input_path']
                return arguments

            try:
                with planning_context(context):
                    analysis = prepare_analysis(analysis, app.registry, resolve)
                if analysis.disposition is not AnalysisDisposition.INVALID:
                    analysis = pt_preparation.apply_choice(analysis, replacements, products)
            except (ResourceAdmissionError, ScientificDiagnostic) as exc:
                result = records.question(record, interaction, (), status='INVALID', diagnostics=(dict(code=exc.code, message=str(exc)),))
                return dict(admitted, preparation_result=result), None, (exc.error if isinstance(exc, ResourceAdmissionError) else ClientError(exc.code, str(exc))), None
        if analysis.disposition is AnalysisDisposition.INVALID:
            diagnostic = dict(code=analysis.error.code, fields=analysis.error.diagnostic_fields)
            if isinstance(analysis.error.__cause__, ScientificDiagnostic):
                diagnostic['message'] = str(analysis.error)
            result = records.question(record, interaction, (), status='INVALID', diagnostics=(diagnostic,))
            return dict(admitted, preparation_result=result), None, ClientError(analysis.error.code, str(analysis.error)), None
        requirements = [r.to_dict() for r in analysis.requirements]
        required_ports = {(r['step_id'],r['port']) for r in requirements}
        for (step_id, port), offers in port_offers.items():
            if (step_id, port) in required_ports:
                continue
            op = next(row for row in analysis.operations if row.step_id == step_id)
            spec = app.registry.get(op.tool_name)
            arg = next(p.members[0].field_name for p in spec.semantic_planning.consumer_ports if p.name == port)
            if op.arguments.get(arg) is None:
                req = ScientificRequirement(analysis.candidate_id, step_id, op.tool_name, None, port, arg, 'resource')
                requirements.append(dict(req.to_dict(), offers=offers))
        from .dialogue_execution import _parameter_input
        for index, requested in enumerate(admitted.get('requested_parameters', ())):
            row = dict(tool=admitted['tool'], argument=requested) if isinstance(requested, str) else requested
            matches = [op for op in analysis.operations if op.tool_name == row['tool']
                and (row.get('native_function') is None or op.arguments.get('function_name') == row['native_function'])
                and (row.get('step_id') is None or op.step_id == row['step_id'])]
            if len(matches) > 1:
                requirements.append(ScientificRequirement(analysis.candidate_id, '@request:' + str(index), row['tool'],
                    row.get('native_function'), row['argument'], row['argument'], 'scope', member=row.get('member'),
                    choices=tuple(op.step_id for op in matches)).to_dict())
            elif len(matches) == 1:
                op = matches[0]
                selection = app.registry.get(op.tool_name).selected_scientific_contract(op.arguments).selection
                if (op.step_id, row['argument']) in reviewed or row['argument'] in selection.get('preparation_parameters', ()):
                    continue
                if op.tool_name == 'analyze_gwas_enrichment':
                    from agent.tools.analysis.gwas_inputs import selected_parameter
                    if selected_parameter(row['argument'], _serialize(op.arguments)):
                        continue
                name, spec = _parameter_input(app.registry, op.tool_name, row['argument'])
                value = op.arguments.get(row['argument'])
                if row['argument'] not in op.arguments or row.get('member') and (not isinstance(value, dict) and not hasattr(value, 'keys') or row['member'] not in value):
                    requested_requirement = ScientificRequirement(analysis.candidate_id, op.step_id, op.tool_name,
                        op.arguments.get('function_name'), row['argument'], row['argument'], 'scalar',
                        member=row.get('member'), choices=tuple(spec.choices))
                    # A missing required argument already has a compiler-owned question.
                    if not any(r['requirement_id'] == requested_requirement.requirement_id for r in requirements):
                        requirements.append(requested_requirement.to_dict())
            else:
                error = ClientError('PLANNER_OUTPUT_INVALID', 'A requested parameter has no selected operation.')
                result = records.question(record, interaction, (), status='INVALID', diagnostics=(dict(code=error.code),))
                return dict(admitted, preparation_result=result), None, error, None
        owner_steps = {r['step_id'] for r in owner_requirements}
        # Review the selected trainer once its method and checkpoint are resolved.
        # Fold requested and compiler-required scalars into the same editable group.
        from agent.tools.analysis import epizoo_sequence
        from agent.tools.analysis.cell_representation import training_review, automatic_warmup
        for op in analysis.operations:
            settings = training_review(app.registry.get(op.tool_name), op.arguments)
            if not settings:
                continue
            prerequisites = [(op.step_id, r['argument']) for r in (*owner_requirements, *requirements)
                             if r['step_id'] == op.step_id and r['argument'] in
                             ('method', 'species', 'assembly', 'resume_checkpoint', 'model_labels', 'condition_column',
                              'control_label', 'resting_label', 'stimulated_label', 'training_genes')]
            if prerequisites:
                for req in requirements:
                    if (req['step_id'] == op.step_id and req['kind'] == 'scalar'
                            and (op.step_id, req['argument']) not in prerequisites):
                        req['waiting_on'] = prerequisites
                continue
            args = op.arguments
            source = (args.get('resume_checkpoint') or args.get('weights_sha256') or args.get('trained_model_sha256')
                      or args.get('sequence_model_sha256') or args.get('seam_weights_sha256'))
            resource = args.get('model_resource_id') or args.get('sequence_model_resource') or args.get('seam_resource')
            name = 'EpiZooSeq' if op.tool_name == epizoo_sequence.TRAIN else op.tool_name
            start = dict(model=args.get('model_type') or args.get('method') or name,
                         identity=source[:12] if isinstance(source,str) else '' if source else resource,
                         resume=bool(args.get('resume_checkpoint') and not args.get('warm_start')),
                         step=args.get('checkpoint_step',0))
            for key, value in settings.items():
                if (op.step_id, key) in reviewed:
                    continue
                req = ScientificRequirement(analysis.candidate_id, op.step_id, op.tool_name, None,
                                            key, key, 'scalar').to_dict()
                existing = next((r for r in owner_requirements if r['requirement_id'] == req['requirement_id']), None)
                if existing is None:
                    existing = dict(req, applicability={})
                    owner_requirements.append(existing)
                existing['applicability'].update(training_review=True, previous_value=value, training_start=start)
                if key == 'warmup_steps' and (rule := automatic_warmup(op.tool_name, op.arguments)):
                    existing['applicability']['automatic_warmup'] = rule
        requirements = [r for r in requirements if not (r['kind'] == 'application' and r['step_id'] in owner_steps)]
        owner_keys = {(r['step_id'],r['argument'],r.get('member')) for r in owner_requirements}
        requirements = [r for r in requirements if (r['step_id'],r['argument'],r.get('member')) not in owner_keys]
        # When an owner observes actual choices for a source, resolve its
        # prerequisites before generic requested-parameter forms for that step.
        observed_keys = ('observed_selection', 'multiple_selection', 'selection_mapping',
                         'selection_builder', 'indexed_selection')
        observed = [r for r in owner_requirements if any(r['applicability'].get(k) for k in observed_keys)
                    or r['kind'] == 'scalar' and r['argument'] in ('method', 'species', 'assembly')]
        requirements = observed + requirements + [r for r in owner_requirements if r not in observed]
        selected = {op.step_id:(op.tool_name, dict(op.arguments)) for op in analysis.operations}
        category_options, requirement_ids = {}, {}
        pending = {(r['step_id'], r['argument']) for r in requirements}
        unresolved_observations = set()

        def wait_for_source(req, operation, operand):
            source = operation.arguments.get(operand)
            dependencies = [(req['step_id'], operand)]
            if isinstance(source, StepOutputRef):
                dependencies.extend(key for key in pending if key[0] == source.step_id)
                unresolved_observations.add((req['step_id'], req['argument']))
            req['waiting_on'] = (*req.get('waiting_on', ()), *dependencies)

        for index, req in enumerate(requirements):
            operation = next((op for op in analysis.operations if op.step_id == req['step_id']), None)
            if operation is None:
                continue
            tool = app.registry.get(operation.tool_name)
            spec = tool.required_arguments.get(req['argument']) or tool.optional_arguments.get(req['argument'])
            plan = spec and spec.planning
            if req['kind'] == 'scalar' and spec and (req.get('member') or
                    spec.accepted_types in ((str,), (bool,)) or set(spec.accepted_types) <= {int, float}):
                req['applicability'] = dict(req.get('applicability', {}), inline_parameter=True)
                if spec.accepted_types == (bool,) and plan and plan.operand_message:
                    req['applicability']['boolean_parameter'] = True
            if plan and plan.selection_options and req['kind'] == 'scalar':
                options = plan.selection_options
                if req['argument'] == 'representations':
                    source = operation.arguments.get('input_path')
                    if isinstance(source, PriorOutputRef):
                        handles = {item.handle for item in context.items if item.binding == source.binding}
                        row = next((r['cell_capabilities'] for r in context.results
                                    if handles.intersection(r.get('reusable_inputs', ()))), {})
                    else:
                        ref = view.source_reference(source, selected)
                        row = next((r for r in current.snapshot.get('dialogue', {}).get('source_fields', ())
                                    if ref and r['resource_id'] == ref.get('resource_id')), {})
                    if stored := row.get('representations'):
                        options = tuple(k for k in options if k in stored or k == 'pca' and row.get('has_tfidf_slot'))
                from .responses import conversation_language
                from agent.locales import message
                locale = conversation_language(state.interactions)
                labels = {'integrated': 'preparation.integratedEmbedding', 'zero_shot': 'preparation.zeroShotEmbedding',
                          'homogeneity': 'preparation.homogeneity'}
                req['applicability'] = dict(req.get('applicability', {}), select_all=False,
                    selection_options=True, multiple_selection=[
                        dict(value=k, label=message(locale, labels[k]) if k in labels else k.upper() if k.islower() else k)
                        for k in options])
            if plan and plan.waiting_on:
                req['waiting_on'] = (*req.get('waiting_on', ()), *((req['step_id'], k) for k in plan.waiting_on))
            if plan and plan.operand_message:
                req = requirements[index] = dict(req, applicability={
                    'operand_message': plan.operand_message, **req.get('applicability', {})})
            if plan and plan.category_field and req['kind'] == 'scalar':
                parent = (req['step_id'], plan.category_field)
                if parent not in pending and not operation.arguments.get(plan.category_field):
                    # An explicitly requested optional label may be the only missing
                    # operand so far. Resolve the declared field on this same step.
                    port = next(p for p in tool.semantic_planning.consumer_ports
                                if any(m.field_name == plan.category_field for m in p.members))
                    requirements.append(ScientificRequirement(analysis.candidate_id, req['step_id'],
                        tool.name, req['native_function'], port.name, plan.category_field, 'scalar',
                        dependencies=('source:bytes',)).to_dict())
                    pending.add(parent)
                if parent in pending:
                    req['waiting_on'] = (*req.get('waiting_on', ()), parent)
                    continue
                observed, source, operand = _category_source(
                    tool, plan.category_field, operation.arguments, selected, app.registry, app.run_store)
                if not source:
                    wait_for_source(req, operation, operand)
                else:
                    from .source_observations import category_choices
                    key = (source['identity'], source['axis'], source['field'], spec.accepted_types)
                    if key not in category_options:
                        category_options[key] = category_choices(observed, source['axis'], source['field'],
                                                                  spec.accepted_types)
                    values = category_options[key]
                    if req.get('choices'):
                        allowed = {(type(v), v) for v in req['choices']}
                        values = [v for v in values if (type(v), v) in allowed]
                    if not values:
                        error = ClientError('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                            'The selected field has no compatible observed categories. Choose a different field.')
                        result = records.question(record, interaction, (), status='INVALID',
                            diagnostics=(dict(code=error.code, message=error.message),))
                        return dict(admitted, preparation_result=result), None, error, None
                    req['choices'] = values
                    req['applicability'] = dict(req.get('applicability', {}), category_source=source)
                continue
            if req['argument'] == 'reference_path':
                inputs = tool.selected_scientific_contract(operation.arguments).inputs
                encoding = inputs.get(req['port'], {}).get('format')
                encodings = tool.source_encodings.get(req['port'], ())
                if encoding == 'h5ad' or 'h5ad' in encodings:
                    req = requirements[index] = dict(req, applicability=dict(
                        req.get('applicability', {}), operand_message=('preparation.referenceAnnotations'
                            if encoding is None and any(fmt in encodings for fmt in ('csv', 'tsv'))
                            else 'preparation.referenceMatrix')))
            if req['kind'] == 'external_input' or (req['kind'] == 'resource'
                    and (req['step_id'], req['port']) in port_offers and not req.get('offers')):
                from .source_observations import source_offers
                scope = (req['step_id'], req['port'])
                offers = (port_offers[scope] if scope in port_offers
                          else source_offers(current, state.interactions, tool, req['port']))
                if (not offers and plan and plan.source_eligibility == PlanningSourceEligibility.UPSTREAM_RESULT_ONLY
                        and not req.get('waiting_on') and req['port'] not in tool.source_input_types):
                    error = ClientError('ACCEPTED_SOURCE_REQUIRED', 'No compatible accepted source is available.')
                    result = records.question(record, interaction, (), status='INVALID', diagnostics=(dict(code=error.code),))
                    return dict(admitted, preparation_result=result), None, error, None
                if offers and (scopes := req.get('applicability', {}).get('association_source_scopes')):
                    from agent.tools.analysis.gwas_inputs import association_source_offers
                    offers = association_source_offers(offers, operation.arguments, scopes)
                if offers:
                    addressed = ScientificRequirement(analysis.candidate_id, req['step_id'], req['tool_name'],
                        req['native_function'],req['port'],req['argument'],'resource',
                        dependencies=tuple(req.get('dependencies', ())))
                    requirement_ids[req['requirement_id']] = addressed.requirement_id
                    requirements[index] = dict(req, **addressed.to_dict(), offers=offers)
                continue
            if req.get('applicability', {}).get('observed_selection'):
                continue
            # Attach exact source identities without expanding the owner's choices.
            offers = source_field_offers(app.registry, current, state.interactions, tool,
                req['argument'], operation.arguments, selected, store=app.run_store,
                applicable_fields=req.get('choices', ()) if req['kind'] == 'scalar' else (),
                excluded=req.get('applicability', {}).get('excluded_source_fields', ()))
            if not offers and plan and plan.observation_source and req['kind'] == 'scalar' and not req.get('choices'):
                port = next(p for p in tool.semantic_planning.consumer_ports if p.name == plan.observation_source)
                wait_for_source(req, operation, port.members[0].field_name)
            presentation = _field_presentation(tool, req['argument'], offers, app.run_store, app.registry,
                owner_counts=req.get('applicability', {}).get('target_reference_counts'))
            if presentation is not None:
                req = requirements[index] = dict(req, applicability=dict(
                    req.get('applicability', {}), observation_field=presentation))
            if offers:
                previous = presentation.get('previous_reference')
                offers.sort(key=lambda offer: offer['value'] != previous)
                field_req = ScientificRequirement(analysis.candidate_id, req['step_id'], req['tool_name'],
                    req['native_function'], req['port'], req['argument'], 'resource',
                    member=req.get('member'), dependencies=tuple(req.get('dependencies', ())))
                requirement_ids[req['requirement_id']] = field_req.requirement_id
                requirements[index] = dict(req, **field_req.to_dict(), offers=offers)
        scopes = requirement_sources((req['step_id'] for req in requirements), analysis.operations, app.registry)
        requirements = [dict(req, **scopes[req['step_id']]) for req in requirements]
        scoped_requirements = {(req['step_id'], req['argument']): req['requirement_id'] for req in requirements}
        blocked = {check: tuple(requirement_ids.get(key, key) for key in keys)
                   for check, keys in analysis.blocked_checks}
        visible_requirements = []
        for req in requirements:
            upstream = tuple(scoped_requirements[key] for key in req.pop('waiting_on', ())
                             if key in scoped_requirements)
            if upstream:
                check = req['step_id'] + ':complete_arguments'
                blocked[check] = tuple(dict.fromkeys(
                    [key for key in blocked.get(check, ()) if key != req['requirement_id']] + list(upstream)))
            elif (req['step_id'], req['argument']) not in unresolved_observations:
                visible_requirements.append(req)
        if unresolved_observations and not visible_requirements:
            error = ClientError('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'Produce and select the source dataset first, with observable fields and categories for this operation.')
            result = records.question(record, interaction, (), status='INVALID',
                diagnostics=(dict(code=error.code, message=error.message),))
            return dict(admitted, preparation_result=result), None, error, None
        requirements = visible_requirements
        if any(r.get('applicability', {}).get('pt_exclusion') for r in requirements):
            requirements = [r for r in requirements if r.get('applicability', {}).get('pt_exclusion')]
        if requirements:
            result = records.question(record, interaction, requirements, blocked=tuple(blocked.items()))
            return dict(admitted, preparation_result=result, native_resource_bindings=bindings_receipt), None, None, None
        admitted = dict(admitted, native_resource_bindings=bindings_receipt)
        plan = compile_analysis(prepared, analysis, app.registry, planner_name=app.runtime.planner.name)
        from .dialogue_execution import _check_parameter_plan, execution_submission
        from .turn_decisions import IntentError
        try:
            if binding := pt_preparation.reference_binding(admitted, analysis.operations, replacements, app.registry):
                bindings_receipt.append(binding)
            current = replace(current, preparation=record, admitted=admitted)
            projected = []
            removed = {producer for producer, _ in replacements.values()} - selected.keys()
            for row in explicit:
                tool, name = row['tool'], row['argument']
                if (tool == pt_preparation.PT_TRAIN and name in PT_DECLARATIONS
                        or tool == pt_preparation.TOOL and name in ('criteria', 'selections') and replacements):
                    matches = [key for key, op in initial.items() if op.tool_name == tool
                               and row.get('step_id') in (None, key)
                               and _serialize(op.arguments.get(name)) == _serialize(row['value'])]
                    if len(matches) != 1:
                        raise IntentError('planning_failed')
                    key, = matches
                    if key in removed or key in supervision:
                        continue
                    if tool == pt_preparation.PT_TRAIN:
                        raise IntentError('planning_failed')
                    # The original declaration belongs to the selected population,
                    # never to a newly derived training-only reference.
                    row = dict(row, step_id=key)
                projected.append(row)
            projected.extend(dict(step_id=key, tool=pt_preparation.PT_TRAIN, argument='training_genes',
                                  native_function=None, value=value) for key, value in supervision.items())
            _check_parameter_plan(app.registry, plan, admitted, state.interactions,
                                  interaction=current, rows=_serialize(projected),
                                  prepared=[_serialize(r) for r in context.task.get('prepared_parameter_values', ())
                                            if r['step_id'] not in removed])
            submission = execution_submission(current)
            if submission and 'registered_input' in submission:
                from .local_resources import LocalResourceAdmission
                LocalResourceAdmission(app._workspace, registry=app.registry).validate_plan(
                    submission, plan, verify_source=False)
        except ResourceAdmissionError as exc:
            result = records.question(record, interaction, (), status='INVALID',
                                      diagnostics=(dict(code=exc.code),))
            return dict(admitted, preparation_result=result), None, exc.error, None
        except IntentError as exc:
            from agent.orchestration.error_policy import safe_message_for
            error = (ClientError('AMBIGUOUS_PARAMETER_SCOPE',
                                'Please identify one unambiguous operation for the scoped scientific parameters.')
                     if exc.reason == 'ambiguous_parameter' else ClientError('PLANNER_OUTPUT_INVALID',
                                safe_message_for('PLANNER_OUTPUT_INVALID')))
            result = records.question(record, interaction, (), status='INVALID',
                                      diagnostics=(dict(code=error.code),))
            return dict(admitted, preparation_result=result), None, error, None
        verification = app.runtime.executor.preflight(plan)
        if not verification.passed:
            error = verification.error or ClientError('PLAN_PREFLIGHT_FAILED', 'Scientific plan preflight failed; execution has not started.')
            result = records.question(record, interaction, (), status='INVALID',
                diagnostics=(dict(code=error.code),))
            return dict(admitted, preparation_result=result), None, error, None
        result = records.question(record, interaction, (), status='READY')
        return dict(admitted, preparation_result=result), None, None, (plan, context, candidate)


def typed_answer(sessions, interaction, state):
    """Reduce every exact preparation answer once, before language dispatch."""
    selection = (interaction.submission or {}).get('clarification_choice') or {}
    if 'handles' not in selection and (not selection.get('handle', '').startswith('spp.') or selection['handle'].endswith('.correct')):
        return None
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    previous = next((i for i in preceding if i.turn_id == selection.get('question_turn_id')), None)
    if previous is None:
        from .session_state import SessionConflictError
        raise SessionConflictError('Unknown preparation question.')
    from .session_state import SessionConflictError
    handle = selection.get('handle')
    if handle and handle.endswith('.execute'):
        if handle not in {c['handle'] for c in records.choices(previous)}:
            raise SessionConflictError('Preparation choice was not offered.')
        task_turns={i.turn_id for i in preceding if i.preparation is not None and i.preparation['task_id']==previous.preparation['task_id']}
        if (records.head(preceding,previous.preparation['task_id'])!=previous or previous.status!='answered'
                or previous.base_generation!=interaction.base_generation or previous.base_revision_id!=interaction.base_revision_id
                or any(t.turn_id in task_turns for t in state.turns)):
            raise SessionConflictError('Prepared execution authorization is stale or already submitted.')
        record=records.record_answers(previous,interaction,{},provenance='exact_submission')
        record['authorization']=dict(question_turn_id=previous.turn_id,question_version=records.observation(previous)['question_version'])
        return records.continued_admission(preceding,record,'turn-'+digest(dict(session=state.session_id,turn=interaction.turn_id))),record,(),None
    selected = records.selected_handles(previous, selection)
    settings = (interaction.submission or {}).get('parameter_overrides', ())
    values, used = {}, set()
    for req in records.observation(previous)['requirements']:
        offered = selected.get(req['requirement_id'])
        if not offered:
            continue
        if offered.get('action') == 'upload_source':
            raise SessionConflictError('Upload a file and explicitly recheck this task before choosing its exact source.')
        if offered.get('action') != 'parameter':
            index = int(offered['handle'].rsplit('.', 1)[1])
            value = (req['choices'][index] if req['kind'] in ('scope', 'scalar') else _serialize(req['offers'][index]))
        else:
            matching = [(i, row) for i, row in enumerate(settings)
                        if req['tool_name'] == row['tool'] and req['argument'] == row['argument']
                        and req['native_function'] == row.get('native_function')
                        and req['step_id'] == row.get('step_id')]
            if len(matching) != 1:
                raise SessionConflictError('Parameter form changed its selected scientific operation.')
            i, setting = matching[0]
            used.add(i)
            value = setting['value']
            if req.get('member') is not None:
                members = {r.get('member') for r in records.observation(previous)['requirements']
                           if r['requirement_id'] in selected and r['step_id'] == req['step_id']
                           and r['argument'] == req['argument']}
                if not hasattr(value, 'keys') or set(value) != members:
                    raise SessionConflictError('Parameter members differ from the selected requirements.')
                value = value[req['member']]
            else:
                tool = sessions._application.registry.get(req['tool_name'])
                spec = tool.required_arguments.get(req['argument'], tool.optional_arguments.get(req['argument']))
                if spec.minimum is not None:
                    from .turn_decisions import IntentError
                    try:
                        spec.validate(req['argument'], value)
                    except ValueError as exc:
                        raise IntentError('invalid_parameter_value', diagnostic_reason=str(exc),
                                          operand=req['argument']) from exc
        values[req['requirement_id']] = value
    if len(used) != len(settings):
        raise SessionConflictError('Unrequested parameter override.')
    record = records.answer_question(preceding, interaction, values=values)
    if len(selected) == 1:
        req = next(r for r in records.observation(previous)['requirements'] if r['requirement_id'] in selected)
        if req['kind'] == 'declaration':
            from .raw_handoff import declaration
            from .turn_decisions import RoleAnswer
            decision = RoleAnswer(pending='@roles', roles=(), **{req['argument']:declaration(value['value'], req['argument'])})
            admitted, needs = source_admission(sessions, interaction, decision)
            return (admitted, record, needs, req['argument'])
        if req['kind'] == 'input_resource':
            return resource_answer_admission(sessions, interaction, record), record, (), None
        if req['kind'] == 'input_role':
            return role_answer_admission(sessions, interaction, record), record, (), None
    if (previous.prerequisite or {}).get('native_failure'):
        from .turn_decisions import ParameterAnswer,ExplicitArgument
        from .dialogue_execution import admit_parameters
        admitted=admit_parameters(sessions,interaction,ParameterAnswer('@parameters',tuple(
            ExplicitArgument(**_serialize(row)) for row in settings)))
        return admitted,record,(),None
    return records.continued_admission(preceding, record,
        'turn-' + digest(dict(session=sessions._interaction_session_id, turn=interaction.turn_id))), record, (), None


def role_requirements(admitted, registry):
    """Task-scoped input needs, before a semantic candidate exists."""
    assigned = {(r['tool'], r['port']) for r in admitted['roles']}
    requirements = []
    for role in admitted['required_roles']:
        if (role['tool'], role['port']) in assigned:
            continue
        tool = registry.get(role['tool'])
        port = next(p for p in tool.semantic_planning.consumer_ports if p.name == role['port'])
        identity = dict(step_id='@task', tool_name=role['tool'], native_function=None,
                        port=role['port'], argument=port.members[0].field_name, member=None, kind='input_role')
        offers = [dict(handle='source.' + str(index), label=member['label'],
                       role=dict(tool=role['tool'], port=role['port'], source='source.' + str(index)),
                       source=_serialize(member))
                  for index, member in enumerate(admitted['registered_input']['members'])]
        requirements.append(dict(identity, requirement_id=digest(identity), candidate_id=None,
                                 dependencies=[], choices=[], offers=offers))
    return requirements


def role_answer_admission(sessions, interaction, record, *, arguments=()):
    """Apply associations through the original source/role legality owner."""
    from .dialogue_execution import _role_completion, _role_binding
    from .local_resources import LocalResourceAdmission
    from .turn_decisions import InputRole
    state = sessions.load(sessions._interaction_session_id)
    original = next(i for i in state.interactions if i.turn_id == record['task_origin'])
    previous = next(i for i in state.interactions if i.turn_id == record['previous'])
    roles = tuple(InputRole(**_serialize(a['value']['role'])) for a in record['answers'])
    owner = LocalResourceAdmission(sessions._application._workspace, registry=sessions._application.registry)
    owner.validate_binding(_role_binding(original, previous, interaction))
    values, roles, missing, metadata = _role_completion(sessions._application.registry,
        original, previous, interaction, roles, arguments)
    admitted = {k: _serialize(v) for k, v in previous.admitted.items()
                if k not in records.PREPARATION_OUTPUT_FIELDS | {'arguments'}}
    admitted.update(kind='request_roles' if missing else 'execute', operation='plan',
        revision_id=interaction.base_revision_id, inputs=values, roles=roles, registered_input=metadata,
        arguments=[_serialize(vars(a)) for a in arguments],
        request_id='turn-' + digest(dict(session=state.session_id, turn=interaction.turn_id)))
    return admitted


def interpreted_roles(sessions, interaction, decision):
    """Reduce an interpreted role answer against the captured canonical task."""
    from .dialogue_execution import _role_binding
    from .session_state import SessionConflictError
    from .turn_decisions import IntentError
    if decision.pending != '@roles':
        raise IntentError('invalid_prerequisite')
    state = sessions.load(sessions._interaction_session_id)
    if state.interactions[-1].turn_id != interaction.turn_id:
        raise IntentError('invalid_prerequisite')
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    original, previous = records.intake_context(interaction, preceding)
    binding = _role_binding(original, previous, interaction)
    requirements = role_requirements(previous.admitted, sessions._application.registry)
    answers = []
    for role in decision.roles:
        matches = [r for r in requirements if (r['tool_name'], r['port']) == (role.tool, role.port)]
        if not matches and _serialize(vars(role)) in _serialize(previous.admitted['roles']):
            continue
        if len(matches) != 1 or not role.source.startswith('source.'):
            raise IntentError('invalid_prerequisite')
        index = int(role.source.split('.')[1])
        if index >= len(binding.members):
            raise IntentError('invalid_prerequisite')
        req = matches[0]
        value = dict(handle=role.source, label=binding.members[index]['label'],
                     role=_serialize(vars(role)), source=_serialize(binding.members[index]))
        answers.append(dict(requirement_id=req['requirement_id'], value=value,
            answering_interaction=interaction.turn_id, question_version=records.observation(previous)['question_version'],
            question_turn_id=previous.turn_id, step_id=req['step_id'], argument=req['argument'],
            member=req['member'], kind=req['kind'], provenance='interpreted_role'))
    record = records.record_answers(previous, interaction,
        {a['requirement_id']:a['value'] for a in answers}, provenance='interpreted_role')
    return role_answer_admission(sessions, interaction, record, arguments=decision.arguments), record


def validate_role_admission(interaction, preceding):
    """Historical replay of canonical role science, without opening files."""
    from .dialogue_execution import _role_completion, _role_binding
    from .turn_decisions import _scientific_arguments, InputRole
    from .session_state import SessionError
    from agent.orchestration.registry import build_default_tool_registry
    admitted, record = interaction.admitted, interaction.preparation
    if not admitted:
        return
    if record['previous'] is None:
        original, previous = interaction, None
        roles = tuple(InputRole(**_serialize(r)) for r in admitted['roles'])
    else:
        original = next(i for i in preceding if i.turn_id == record['task_origin'])
        previous = next(i for i in preceding if i.turn_id == record['previous'])
        if not record['answers'] or any(a['kind'] != 'input_role' for a in record['answers']):
            # Once intake finishes, normal exact candidate answers retain its
            # admitted sources; verify the entire admission, not a new intake.
            expected = records.continued_admission(preceding, record, admitted['request_id'])
            actual = {k: _serialize(v) for k, v in admitted.items()
                      if k not in records.PREPARATION_OUTPUT_FIELDS}
            if actual != expected:
                raise SessionError('Canonical role task changed after intake.')
            return
        roles = tuple(InputRole(**_serialize(a['value']['role'])) for a in record['answers'])
        binding = _role_binding(original, previous, interaction)
        for answer in record['answers']:
            index = int(answer['value']['role']['source'].split('.')[1])
            if index >= len(binding.members) or _serialize(binding.members[index]) != _serialize(answer['value']['source']):
                raise SessionError('Canonical role answer changed its exact source identity.')
        if admitted['required_roles'] != original.admitted['required_roles'] or admitted['tool'] != original.admitted['tool']:
            raise SessionError('Canonical role task changed its requested operations.')
    values, roles, missing, metadata = _role_completion(build_default_tool_registry(), original, previous,
        interaction, roles, _scientific_arguments(_serialize(admitted.get('arguments', []))))
    if (values != _serialize(admitted['inputs']) or roles != _serialize(admitted['roles'])
            or metadata != _serialize(admitted['registered_input']) or interaction.prerequisite is not None):
        raise SessionError('Canonical role admission changed its scientific binding.')
    if missing:
        result = records.observation(interaction)
        if result is None or _serialize(result['requirements']) != role_requirements(admitted, build_default_tool_registry()):
            raise SessionError('Canonical intake lost its unresolved roles.')


def resume_resource_conflict(previous, captured):
    if captured is None:
        return False
    current = {row['input_set_id']: row for row in captured['catalog']}
    old = previous.admitted or {}
    return (any(row['input_set_id'] in current and row != current[row['input_set_id']]
                for row in old.get('resource_catalog', ()))
            or any(key in old.get('raw_resource_evidence', {}) and value != old['raw_resource_evidence'][key]
                   for key, value in captured.get('evidence', {}).items()))


def saved_admission(interaction, preceding):
    """Read a saved admission or reconstruct it from an interrupted answer ledger."""
    if interaction.admitted is not None or not records.interrupted_answer(interaction):
        return interaction.admitted
    record = interaction.preparation
    if record.get('resume'):
        return resume_admission(interaction, preceding, record)
    return records.continued_admission(preceding, record, None)


def resume_admission(interaction, preceding, record):
    """Retain exact admission, recapturing only explicit unbound role offers."""
    previous = next(i for i in preceding if i.turn_id == record['previous'])
    original_admission = saved_admission(previous, preceding[:preceding.index(previous)])
    admitted = {k: _serialize(v) for k, v in original_admission.items()
                if k not in records.PREPARATION_OUTPUT_FIELDS}
    admitted.update(revision_id=interaction.base_revision_id,
        request_id='turn-' + digest(dict(session=record['task_id'], turn=interaction.turn_id, action='resume')))
    if records.interrupted_answer(previous):
        return admitted
    settings = (interaction.submission or {}).get('parameter_overrides', ())
    if settings:
        from .session_state import SessionConflictError
        operand = records.current_requirement(records.observation(previous))
        if (len(settings) != 1 or not operand or not operand.get('applicability', {}).get('reference_upload')
                or interaction.base_generation != previous.base_generation
                or interaction.base_revision_id != previous.base_revision_id):
            raise SessionConflictError('A reference selection requires its current upload question.')
        setting, = settings
        if ((setting.get('step_id'), setting.get('tool'), setting.get('argument'), setting.get('native_function')) !=
                (operand['step_id'], operand['tool_name'], operand['argument'], operand['native_function']) or
                any(setting.get(k) is not None for k in ('port','source','resource_id'))):
            raise SessionConflictError('Uploaded reference must bind to its requested scientific role.')
        admitted.setdefault('uploaded_reference_bindings', {}).setdefault(operand['step_id'], {})[operand['argument']] = setting['value']
    captured = interaction.snapshot.get('preparation_resources')
    if captured is not None and 'resource_catalog' in admitted and not resume_resource_conflict(previous, captured):
        from .resource_continuation import catalog
        from .input_sets import ScientificInputSet
        from .raw_handoff import _extend_catalog
        current = catalog(tuple(ScientificInputSet(**_serialize(row)) for row in captured['catalog']))
        old = admitted['resource_catalog']
        current_ids = {row['input_set_id'] for row in current}
        admitted['resource_catalog'] = _extend_catalog(old,
            [row for row in old if row['input_set_id'] not in current_ids] + current)
        if 'evidence' in captured:
            old_evidence = admitted['raw_resource_evidence']
            additions = _serialize(captured['evidence'])
            admitted['raw_resource_evidence'] = {**old_evidence, **additions}
            field = records.intake_task(preceding, record)
            if field + '_context' in admitted:
                admitted[field + '_context']['catalog'] = admitted['raw_resource_evidence']
    if record['candidate_origin'] is None and records.intake_task(preceding, record) == 'roles':
        from .dialogue_execution import _role_binding
        original = next(i for i in preceding if i.turn_id == record['task_origin'])
        binding = _role_binding(original, previous, interaction)
        metadata = binding.attribution()
        metadata['roles'] = _serialize(previous.admitted['roles'])
        admitted['registered_input'] = metadata
    elif record['candidate_origin'] is None and records.intake_task(preceding, record) in {'fastq','bam','fragments','annotation'}:
        from .raw_handoff import source_binding
        field = records.intake_task(preceding, record)
        original = next(i for i in preceding if i.turn_id == record['task_origin'])
        binding = source_binding(original, previous, interaction, field)
        if binding is not None:
            old = admitted.get(field + '_sources')
            metadata = binding.attribution()
            if admitted.get('registered_input') == old:
                admitted['registered_input'] = metadata
            admitted[field + '_sources'] = metadata
    return admitted


def resume(sessions, interaction, task_id):
    """Revalidate a task and continue an authorized answer or reference binding."""
    from .turns import _update, TurnOutcome, _prepare_research
    from .interactive_schemas import ClientError
    state = sessions.load(sessions._interaction_session_id)
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    previous = records.head(preceding, task_id)
    interrupted = previous is not None and records.interrupted_answer(previous)
    def unavailable():
        error = ClientError('PREPARATION_RESUME_UNAVAILABLE', 'This analysis has no preparation that can be resumed.')
        _update(sessions, interaction.turn_id, status='failed')
        return TurnOutcome('execute', 'failed', text=error.message, error=error)
    if not records.resumable(state, previous) or (records.observation(previous) is None and not interrupted):
        return unavailable()
    if previous.status not in {'clarification','failed','answered'} and not (
            interrupted and previous.status in {'interpreting', 'admitted'}
            and not sessions._store.is_processing(sessions._interaction_session_id, previous.turn_id)):
        return unavailable()
    if interrupted and any((interaction.submission or {}).get(key) for key in (
            'parameter_overrides', 'attachments', 'registered_input', 'execution_inputs')):
        return unavailable()
    old = previous.preparation
    record = dict(version=records.VERSION, task_id=task_id, task_origin=old['task_origin'],
        candidate_id=old['candidate_id'], candidate_origin=old['candidate_origin'],
        previous=previous.turn_id, answers=[],
        resume=dict(base_generation=previous.base_generation, base_revision_id=previous.base_revision_id))
    admitted = resume_admission(interaction, preceding, record)
    submitted_reference = (interaction.submission or {}).get('parameter_overrides')
    continue_answer = interrupted or (submitted_reference and record['candidate_id'] is not None and admitted['kind'] == 'execute')
    if continue_answer:
        record['resume']['continue_answer'] = True
    original = next(i for i in preceding if i.turn_id == record['task_origin'])
    def invalid(code, message):
        result = records.question(record, interaction, (), status='INVALID', diagnostics=({'code':code},))
        _update(sessions, interaction.turn_id, preparation=record,
            admitted=dict(admitted, preparation_result=result), status='failed')
        return TurnOutcome('execute','failed',text=message,error=ClientError(code,message))
    if interrupted and (interaction.base_generation != previous.base_generation
                        or interaction.base_revision_id != previous.base_revision_id):
        return invalid('PREPARATION_CONTEXT_CHANGED', 'The analysis context changed after the answer was recorded.')
    if resume_resource_conflict(previous, interaction.snapshot.get('preparation_resources')):
        return invalid('PREPARATION_RESOURCE_CHANGED',
                       'A captured scientific resource definition changed; its original identity is preserved.')
    candidate = records.candidate_for(preceding, record)
    from agent.orchestration.semantic_compiler import SemanticContextSource
    if (interaction.base_revision_id != original.base_revision_id
            and ((original.admitted or {}).get('context') == 'current'
                 or (original.admitted or {}).get('input_results')
                 or candidate is not None and any(isinstance(source, SemanticContextSource)
                    for step in candidate.steps for source in step.sources))):
        return invalid('PREPARATION_CONTEXT_CHANGED',
                       'The original accepted-result context changed; select the original scientific context before continuing.')
    try:
        verified = validate_direct_source(preceding, record)
        from .local_resources import LocalResourceAdmission
        owner = LocalResourceAdmission(sessions._application._workspace, registry=sessions._application.registry)
        if admitted.get('registered_input'):
            owner.validate_binding(owner._submission_binding(dict(
                registered_input=admitted['registered_input'], execution_inputs=admitted['inputs'])))
        elif (original.submission or {}).get('registered_input'):
            from .dialogue_execution import execution_submission
            selected_submission = execution_submission(original)
            if selected_submission.get('registered_input') is not None:
                owner.validate_submission(selected_submission)
        else:
            for key, value in admitted.get('inputs', {}).items():
                if key.endswith('_path') and isinstance(value, str):
                    pin = admitted['inputs'].get(key.removesuffix('_path') + '_sha256')
                    captured = records.origin_record(preceding, record)['task']['sources']
                    if pin is None and captured.get('source_path') == value:
                        pin = captured.get('source_sha256')
                    if pin is None and record['candidate_origin'] is not None:
                        acquisition = next(i.preparation for i in preceding if i.turn_id == record['candidate_origin'])
                        pin = next((p['source_sha256'] for p in acquisition.get('source_pins', ())
                                    if p['source_path'] == value), None)
                    if pin is None or verified.get(value) != pin:
                        return invalid('PREPARATION_SOURCE_CHANGED',
                                       'The original input has no verifiable unchanged byte identity.')
        from .raw_handoff import declaration, source_handles
        for field in ('fastq','bam','fragments','annotation'):
            if field in admitted and admitted.get(field + '_sources'):
                members = admitted[field + '_sources']['members']
                handles = source_handles(declaration(_serialize(admitted[field]), field))
                owner.validate_members([members[int(handle.split('.')[1])] for handle in handles])
        for bindings in records.resource_bindings(preceding, record).values():
            for answer in bindings.values():
                component = answer.get('component')
                if component is not None and verified.get(component['path']) != component['sha256']:
                    return invalid('PREPARATION_RESOURCE_CHANGED', 'A selected scientific reference changed.')
    except (ValueError, OSError, KeyError):
        return invalid('PREPARATION_SOURCE_CHANGED', 'A captured scientific source or resource is unavailable or changed.')
    if continue_answer:
        admitted, plan, outcome = _prepare_research(sessions, interaction, admitted, record=record)
        if outcome is not None:
            return outcome
        from .turns import _execute_prepared
        return _execute_prepared(sessions, interaction, admitted, plan)
    # Candidate-less declaration tasks recapture their unresolved observations;
    # answering the refreshed question owns first semantic acquisition.
    intake_needs = None
    if candidate is None and admitted.get('kind') not in {'request_roles', 'request_resources'}:
        if records.intake_task(preceding, record) not in {'fastq','bam','fragments','annotation'}:
            return invalid('PREPARATION_INTAKE_UNAVAILABLE', 'This task has no reusable canonical intake.')
        observation_turn = previous
        while not records.observation(observation_turn)['requirements'] and observation_turn.preparation['previous'] is not None:
            observation_turn = next(i for i in preceding if i.turn_id == observation_turn.preparation['previous'])
        intake_needs = records.observation(observation_turn)['requirements']
        if not intake_needs:
            return invalid('PREPARATION_INTAKE_UNAVAILABLE', 'This task has no captured intake requirements.')
    try:
        admitted, _, error, _ = prepare(sessions, state, interaction, admitted, record=record, intake_needs=intake_needs)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        # A record may already be published by preparation; retain that exact
        # identity while reporting failed revalidation, never fallback planning.
        return invalid('PREPARATION_REVALIDATION_FAILED', 'Scientific preparation could not revalidate the original context.')
    result = admitted['preparation_result']
    status = 'clarification' if result['status'] == 'NEEDS_INPUT' else 'failed' if result['status'] == 'INVALID' else 'answered'
    _update(sessions, interaction.turn_id, preparation=record, admitted=admitted, status=status)
    if status == 'clarification':
        from .turn_decisions import Clarify
        return TurnOutcome('clarify', status, Clarify('missing_parameter_value',
            tuple(r['argument'] for r in result['requirements']), True))
    return TurnOutcome('answer' if status == 'answered' else 'execute', status,
        text='Preparation rechecked; scientific execution has not started.', error=error)


def resource_requirements(sessions, interaction, admitted):
    """Typed operator configuration need before selecting scientific operations."""
    from .resource_continuation import offers
    from .input_sets import ScientificInputSet
    options = offers(interaction.submission, tuple(ScientificInputSet(**_serialize(r))
        for r in admitted['resource_catalog']))
    if 'reference_requirement' in admitted:
        from .reference_supplementation import choices, input_set
        resource_owner = getattr(sessions, '_reference_resources', None)
        options = ([] if resource_owner is None else [dict(handle='resource.'+s.input_set_id, label=s.label)
            for s in (input_set(r) for r in choices(resource_owner, sessions._interaction_session_id,
                admitted['reference_requirement'], origin_turn_id=interaction.turn_id))])
    requirement = ScientificRequirement('', '@task', admitted['tool'], None,
        'configuration', 'resource', 'input_resource').to_dict()
    return [dict(requirement, offers=[_serialize(o) for o in options],
                 messages=['Select the configured scientific resource for this captured source.'])]


def resource_answer_admission(sessions, interaction, record, *, arguments=()):
    from .resource_continuation import complete
    state = sessions.load(sessions._interaction_session_id)
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    origin, previous = records.intake_context(interaction, preceding)
    answer, = record['answers']
    return complete(sessions, interaction, origin, previous, answer['value']['handle'], arguments,
        reference_resources=getattr(sessions, '_reference_resources', None))


def interpreted_resource(sessions, interaction, decision):
    from .turn_decisions import IntentError
    state = sessions.load(sessions._interaction_session_id)
    if decision.pending != '@resources' or state.interactions[-1].turn_id != interaction.turn_id:
        raise IntentError('invalid_prerequisite')
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    _, previous = records.intake_context(interaction, preceding)
    selected = next((c for c in records.choices(previous) if c['handle'] == decision.choice), None)
    matches = [(r, o) for r in records.observation(previous)['requirements'] if r['kind'] in ('input_resource','resource')
               for o in r.get('offers', ()) if (selected is not None and selected['requirement_id'] == r['requirement_id']
                   and selected['choice_identity'] == o['handle']) or (selected is None and o['handle'] == decision.choice)]
    if len(matches)!=1:
        raise IntentError('invalid_prerequisite')
    req, option = matches[0]
    correction = records.correction_requirement(interaction, preceding)
    if correction is not None and correction != req:
        raise IntentError('invalid_prerequisite')
    record = records.answer_question(preceding, interaction,
        values={req['requirement_id']:_serialize(option)}, interpreted=True)
    if req['kind'] == 'input_resource':
        return resource_answer_admission(sessions, interaction, record, arguments=decision.arguments), record
    if decision.arguments:
        raise IntentError('invalid_prerequisite')
    return records.continued_admission(preceding, record,
        'turn-' + digest(dict(session=state.session_id, turn=interaction.turn_id))), record


def source_admission(sessions, interaction, decision):
    """Invoke the existing scientific declaration owner without pending storage."""
    from .raw_handoff import admit
    return admit(sessions, interaction, decision, getattr(sessions, '_input_sets', ()),
                 reference_resources=getattr(sessions, '_reference_resources', None))


def interpreted_source(sessions, interaction, decision):
    from .turn_decisions import IntentError
    state = sessions.load(sessions._interaction_session_id)
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    original, previous = records.intake_context(interaction, preceding)
    field = records.intake_task(preceding, previous.preparation)
    if decision.pending != '@roles' or state.interactions[-1].turn_id != interaction.turn_id:
        raise IntentError('invalid_prerequisite')
    if getattr(decision, field) is None and not decision.arguments and not decision.unknown_fields:
        raise IntentError('invalid_prerequisite')
    admitted, needs = source_admission(sessions, interaction, decision)
    # Interpret resource intent through the scientific owner, then bind the
    # selected component to one captured requirement through the same reducer.
    addition = getattr(decision, field)
    if (previous.preparation['candidate_origin'] is not None and addition is not None
            and (getattr(addition, 'resource', None) is not None
                 or getattr(addition, 'resource_preference', None) is not None)):
        chosen = admitted.get('raw_resource_choice') or admitted.get(field, {}).get('resource')
        matches = [(r, o) for r in records.observation(previous)['requirements'] if r['kind']=='resource'
                   for o in r.get('offers', ()) if o['handle'] == chosen]
        if len(matches) > 1:
            raise IntentError('invalid_prerequisite')
        if not matches:
            record = records.record_answers(previous, interaction, {}, provenance='interpreted_source')
            record['declarations'] = records.declaration_changes(previous, interaction, admitted, field,
                records.origin_record(preceding, record)['task']['sources'])
            return admitted, record, needs, field
        from .turn_decisions import ResourceAnswer
        resource_admitted, record = interpreted_resource(sessions, interaction, ResourceAnswer('@resources', chosen))
        changes = records.declaration_changes(previous, interaction, admitted, field,
            records.origin_record(preceding, record)['task']['sources'])
        changes = [c for c in changes if c['member'] not in {'resource','resource_preference'}]
        if not changes and not decision.arguments and not decision.unknown_fields:
            return resource_admitted, record, (), field
        record['declarations'] = records.declaration_changes(previous, interaction, admitted, field,
            records.origin_record(preceding, record)['task']['sources'])
        return admitted, record, needs, field
    record = records.record_answers(previous, interaction, {}, provenance='interpreted_source')
    required = [r for r in records.observation(previous)['requirements']
                if r['kind']=='declaration' and r['argument']==field]
    if required:
        value = dict(addition=_serialize(admitted[field+'_addition']),
                     unknown_fields=_serialize(admitted.get('unknown_fields', ())),
                     arguments=_serialize(admitted.get('arguments', ())))
        record = records.record_answers(previous, interaction, {required[0]['requirement_id']:value},
                                         provenance='interpreted_source')
    else:
        record['declarations'] = records.declaration_changes(previous, interaction, admitted, field,
            records.origin_record(preceding, record)['task']['sources'])
        from .turn_decisions import SourceFieldArgument
        values = {}
        for argument in decision.arguments:
            if not isinstance(argument, SourceFieldArgument):
                continue
            matches = [(req, offer) for req in records.observation(previous)['requirements']
                if req['tool_name'] == argument.tool and req['argument'] == argument.argument
                for offer in req.get('offers', ()) if offer.get('source_field', {}).get('source') == argument.source
                and offer.get('value') == argument.value]
            if len(matches) > 1:
                raise IntentError('ambiguous_parameter')
            if matches:
                req, offer = matches[0]
                values[req['requirement_id']] = _serialize(offer)
        if values:
            record = dict(records.record_answers(previous, interaction, values, provenance='interpreted_resource'),
                          declarations=record['declarations'])
    return admitted, record, needs, field


def validate_source_admission(interaction, preceding):
    """Use the scientific owner's pure provenance replay, with canonical ancestry."""
    from .raw_handoff import validate, declaration, declaration_dict
    from .session_state import SessionError
    validate(interaction, preceding)
    if not interaction.admitted:
        return
    record = interaction.preparation
    field = records.intake_task((*preceding, interaction), record)
    for answer in record['answers']:
        if answer['kind'] != 'declaration':
            continue
        if answer['provenance'] == 'exact_submission':
            expected = declaration_dict(declaration(_serialize(answer['value']['value']), field))
            if _serialize(interaction.admitted[field+'_addition']) != expected:
                raise SessionError('Exact declaration differs from its captured value.')
        else:
            expected = dict(addition=_serialize(interaction.admitted[field+'_addition']),
                unknown_fields=_serialize(interaction.admitted.get('unknown_fields', ())),
                arguments=_serialize(interaction.admitted.get('arguments', ())))
            if _serialize(answer['value']) != expected:
                raise SessionError('Interpreted declaration differs from its recorded evidence.')


def interpreted_parameters(sessions, interaction, decision):
    from .turn_decisions import IntentError
    from dataclasses import asdict
    state = sessions.load(sessions._interaction_session_id)
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    _, previous = records.intake_context(interaction, preceding)
    if decision.pending != '@parameters' or state.interactions[-1].turn_id != interaction.turn_id:
        raise IntentError('invalid_prerequisite')
    records.validate_exact_submission(preceding, interaction, previous)
    correction = records.correction_requirement(interaction, preceding)
    values, grounding = {}, {}
    for declaration in decision.arguments:
        from .dialogue_execution import _bind_arguments
        bound = _bind_arguments(sessions._application.registry, interaction.utterance, {}, (declaration,))
        if len(bound) != 1:
            raise IntentError('invalid_parameter_value')
        declared_value, = bound.values()
        matches = [r for r in records.observation(previous)['requirements'] if r['kind']=='scalar'
            and r['tool_name'] == declaration.tool and r['argument'] == declaration.argument
            and r['native_function'] == getattr(declaration,'native_function',None)
            and (r.get('member') is None or isinstance(declared_value, dict) and r['member'] in declared_value)
            and getattr(declaration,'step_id',r['step_id']) == r['step_id']]
        if len({r['step_id'] for r in matches}) != 1:
            raise IntentError('ambiguous_parameter')
        for req in matches:
            if correction is not None and correction['requirement_id'] != req['requirement_id']:
                raise IntentError('invalid_prerequisite')
            key=req['requirement_id']
            if key in values:
                raise IntentError('conflicting_scientific_parameter')
            grounding[key] = asdict(declaration)
            values[key] = records.answer_value(req, declared_value)
    if not values:
        raise IntentError('invalid_parameter_value')
    record = records.record_answers(previous, interaction, values, provenance='interpreted_parameter')
    for answer in record['answers']:
        answer['grounding'] = grounding[answer['requirement_id']]
    admitted = records.continued_admission(preceding, record,
        'turn-' + digest(dict(session=state.session_id,turn=interaction.turn_id)))
    return admitted, record
