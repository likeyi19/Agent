"""Route explicit new-science commands to the existing Planner/Application.

There is no scientific implementation or implicit workflow/output completion
here. Structured inputs come from the caller; output selection is explicit and
validated against the actual plan before any execution is allowed.
"""
from collections.abc import Mapping
from dataclasses import asdict, replace
import re

from agent.orchestration.semantic_prompt import capability_overview, parameter_description
from agent.schemas.orchestration import _serialize, freeze_json_mapping
from .session_state import OutputSelection, SessionTurn, SessionConflictError, digest, selection_uses
from .turn_decisions import (IntentError, ExplicitArgument, ScalarChoiceArgument, SourceFieldArgument, _scientific_arguments,
    visualization_operands,
)




def _parameter_input(registry, tool_name, argument_name):
    """Resolve a canonical scalar identity using its registered request port."""
    if not registry.contains(tool_name):
        raise IntentError('unsupported_intent')
    tool = registry.get(tool_name)
    if argument_name not in tool.parameter_bindings:
        if argument_name in tool.required_arguments or argument_name in tool.optional_arguments:
            raise IntentError('unsupported_intent')
        raise IntentError('invalid_parameter_value')
    alias = tool.parameter_bindings[argument_name]
    if alias is None:
        raise IntentError('ambiguous_parameter')
    return alias, tool.required_arguments.get(argument_name) or tool.optional_arguments[argument_name]



def captured_input_group(interaction):
    """Use the received membership. Historical views are reconstructed only on replay."""
    from .local_resources import LocalResourceAdmission, available_input_view, _candidate_view
    submitted = interaction.submission or {}
    if submitted.get('candidate_input'):
        submitted = _candidate_view(interaction).submission
    elif submitted.get('available_input'):
        submitted = available_input_view(interaction).submission
    if (submitted.get('registered_input') or {}).get('composition') == 'scientific-files.v1':
        return LocalResourceAdmission._submission_binding(submitted)


def _argument_fields(registry, interaction, *, declarations=()):
    fields = {row['source']:row for row in interaction.snapshot.get('dialogue', {}).get('source_fields', ())}
    result = {}
    for item in declarations:
        if isinstance(item, SourceFieldArgument):
            spec = _parameter_input(registry, item.tool, item.argument)[1]
            axis = spec.planning.observation_axis
            if item.source not in fields:
                raise IntentError('invalid_reference')
            row = fields[item.source]
            if axis != 'obs':
                row = row.get('axes', {}).get(axis, {})
            result[item.tool, item.argument] = row.get('fields', ())
    return result


def parameter_inputs(registry, tools=None):
    """Registered declarations and their exact request aliases."""
    for tool_name in registry.names() if tools is None else tools:
        tool = registry.get(tool_name)
        for name, alias in tool.parameter_bindings.items():
            if alias is not None:
                yield tool, name, alias, tool.required_arguments.get(name) or tool.optional_arguments[name]


def scientific_parameters(registry, tools=None):
    """Offer registered scientific choices and native defaults, never input values."""
    offered = []
    for tool, name, _, spec in parameter_inputs(registry, tools):
        tool_name = tool.name
        item = dict(tool=tool_name, argument=name,
                    **parameter_description(tool, name, spec))
        offered.append(item)
    return offered


def scientific_capabilities(registry):
    return {name: capability_overview(registry.get(name)) for name in registry.planning_names}


def _research_intent(interaction, decision):
    """Bind selected metadata to its captured result group, never to a filename."""
    from .turn_decisions import _validate_comparison, _validate_visualization, _validate_export
    get = decision.get if isinstance(decision, Mapping) else lambda key, default=None: getattr(decision, key, default)
    rows = interaction.snapshot.get('dialogue', {}).get('results', ())
    by_handle = {row['handle']: row for row in rows}
    references = list(get('references', ()))
    input_results = list(get('input_results', ()))
    from .turn_decisions import _validate_input_results
    _validate_input_results(tuple(input_results))
    if any(handle not in by_handle for handle in input_results):
        raise IntentError('invalid_reference')
    drawing, comparison = get('visualization'), get('comparison')
    # ScientificQuestion.comparison is an accepted answer target, not a request
    # to bind one of the outputs of a newly planned calculation.
    if not isinstance(comparison, Mapping) or 'left' not in comparison:
        comparison = None
    delivery = list(get('delivery', ()))
    if drawing is not None:
        _validate_visualization(drawing, planned=get('intent') != 'scientific')
        if 'visualization' not in delivery:
            delivery.append('visualization')
        for operand, key, role in visualization_operands(drawing):
            handle = operand[key]
            if role == 'evaluation_plot' and not handle.startswith('source.'):
                if not set(drawing['views']) <= set(by_handle.get(handle, {}).get('evaluation_views', ())):
                    raise IntentError('invalid_reference')
            if role == 'qc' and handle not in by_handle:
                raise IntentError('invalid_reference')
            if role == 'coordinates' and handle != 'new':
                if handle.startswith('source.'):
                    handle, _, slot = handle.partition(':')
                    if not any(row['source'] == handle and slot in row.get('axes', {}).get('obsm', {}).get('fields', ())
                               for row in interaction.snapshot['dialogue'].get('source_fields', ())):
                        raise IntentError('invalid_reference')
                elif ':' in handle:
                    handle, _, slot = handle.partition(':')
                    if slot not in by_handle.get(handle, {}).get('cell_capabilities', {}).get('coordinate_slots', ()):
                        raise IntentError('invalid_reference')
                elif not by_handle.get(handle, {}).get('cell_capabilities', {}).get('coordinates'):
                    raise IntentError('invalid_reference')
            if handle.startswith('source.'):
                from .result_reading import _captured_source_binding
                binding = _captured_source_binding(interaction)
                from .local_resources import file_handle
                members = binding.members if hasattr(binding, 'members') else [vars(binding)]
                if handle not in {file_handle(m) for m in members}:
                    raise IntentError('invalid_reference')
            if handle.startswith('g') and handle not in references:
                references.append(handle)
    if comparison is not None:
        _validate_comparison(comparison)
        if 'comparison' not in delivery:
            delivery.append('comparison')
        references.extend(h for h in (comparison['left'], comparison['right'])
                          if h != 'new' and h not in references)
    export = get('export')
    if export is not None:
        _validate_export(export)
        if get('intent', 'scientific') != 'scientific':
            raise IntentError('unsupported_intent')
        if 'export' not in delivery:
            delivery.append('export')
        measurement = export['measurement']
        if measurement.startswith('source.'):
            from .result_reading import _captured_source_binding
            from .local_resources import ResourceAdmissionError
            try:
                binding = _captured_source_binding(interaction)
            except ResourceAdmissionError as exc:
                raise IntentError('invalid_reference') from exc
            from .local_resources import file_handle
            members = binding.members if hasattr(binding, 'members') else [vars(binding)]
            if measurement not in {file_handle(m) for m in members}:
                raise IntentError('invalid_reference')
        operands = [measurement, *(r['output'] for slot in ('observations', 'representations') for r in export[slot])]
        references.extend(h for h in operands if h.startswith('g') and h not in references)
    if any(handle not in by_handle for handle in references):
        raise IntentError('invalid_reference')
    if len(set(references)) != len(references):
        raise IntentError('invalid_reference')
    unfulfilled = get('unfulfilled', ())
    if any(text not in interaction.utterance for text in unfulfilled):
        raise IntentError('ungrounded_operand')
    return {k:v for k,v in dict(input_results=input_results, references=references, delivery=delivery,
                               unfulfilled=list(unfulfilled),
                               visualization=_serialize(drawing), comparison=comparison, export=export).items() if v}


def argument_value(declaration, specification, utterance, *, field_choices=None, recorded_value=None):
    """Read one declared value against its own parameter definition."""
    from .turn_decisions import admit_scientific_argument
    parameter = declaration.tool + '.' + declaration.argument
    column = specification.planning.observation_source is not None
    if (not isinstance(declaration, ExplicitArgument) and not column and not specification.planning.conversational_count
            and not specification.planning.selection_options
            and specification.planning.conversational_choice != isinstance(declaration, ScalarChoiceArgument)):
        raise IntentError('unsupported_intent', diagnostic_reason='parameter_form_mismatch',
                          operand='parameter.form')
    try:
        if isinstance(declaration, ExplicitArgument):
            value = _serialize(declaration.value)
            specification.validate(declaration.argument, value)
        else:
            value = admit_scientific_argument(declaration, utterance, specification,
                observation_fields=(field_choices or {}).get((declaration.tool, declaration.argument)),
                recorded_value=recorded_value)
    except IntentError as exc:
        raise IntentError(exc.reason, diagnostic_reason=exc.diagnostic_reason,
            operand=exc.operand, parameters=(parameter,)) from exc
    return value


def _validate_implementation(tool, evidence, utterance):
    """Ground the explicit package choice once, at interpretation admission."""
    names = {tool.name.casefold()}
    if tool.native_functions is not None:
        names.add(tool.native_functions.package.casefold())
    if (evidence.casefold() not in names
            or not re.search(r'(?<![A-Za-z0-9_])' + re.escape(evidence) + r'(?![A-Za-z0-9_])', utterance)):
        raise IntentError('ungrounded_operand')



def execution_submission(interaction):
    admitted = interaction.admitted or {}
    if 'registered_input' in admitted:
        metadata = admitted['registered_input']
        if metadata and metadata.get('composition') != 'scientific-files.v1':
            return dict(registered_input=metadata, execution_inputs=admitted['inputs'])
        return None
    if (interaction.preparation or {}).get('task_version'):
        return None
    return interaction.submission


def is_execution_command(utterance):
    # Retained only for M17.2 candidate command evidence. Generic admission
    # follows the typed interpreter decision without classifying language again.
    command = re.sub(r'^(?:please\s+|(?:can|could|would) you\s+)', '', utterance.strip(), flags=re.I)
    return bool(re.match(r'^(?:run|compute|perform|test|reannotate|annotate|inspect|build|prepare|evaluate|adapt|transfer|select)\b', command, re.I))



def _received_origin(interaction, interactions):
    # Historical presentation can point at the original received message.
    key = (interaction.preparation or {}).get('task_origin') or (
        interaction.admitted or {}).get('visualization_continuation', {}).get('source_turn_id')
    if key is None:
        return interaction
    if isinstance(interactions, Mapping):
        return interactions[key]
    return next(i for i in interactions if i.turn_id == key)


def delivery_source(state, interaction):
    """Return the execution and received request that own the delivery intent."""
    # Current records carry the delivery request and exact output uses on this execution.
    return interaction, _received_origin(interaction, state.interactions)


def planning_task(interaction, state, registry=None):
    """Keep the original task through prerequisites; rebind only exact groups."""
    origin = interaction
    admitted = origin.admitted or {}
    task = {k:_serialize(admitted[k]) for k in ('input_results', 'references', 'delivery', 'unfulfilled', 'visualization', 'comparison') if k in admitted}
    from .turn_context import ordinary_clarification
    ordinary = ordinary_clarification(origin.snapshot, state)
    if ordinary:
        task['ordinary_clarification'] = ordinary
    current = interaction.admitted or {}
    if current.get('candidates'):
        task['candidates'] = current['candidates']
    if current.get('tool'):
        task['tool'] = current['tool']
    if current.get('implementation_evidence'):
        task['requested_implementation'] = current['tool']
    return task


def admit(sessions, interaction, decision, inputs):
    intent = _research_intent(interaction, decision)
    if decision.target not in sessions._application.registry.names():
        raise IntentError('unsupported_intent')
    values = {} if inputs is None else _serialize(freeze_json_mapping(inputs, 'execution_inputs'))
    admitted = dict(kind='execute', operation='plan', tool=decision.target, revision_id=interaction.base_revision_id,
                request_id='turn-' + digest(dict(session=sessions._interaction_session_id, turn=interaction.turn_id)),
                inputs=values)
    admitted.update(intent)
    if decision.candidates:
        if not set(decision.candidates) <= set(sessions._application.registry.planning_names):
            raise IntentError('unsupported_intent')
        admitted['candidates'] = list(decision.candidates)
    if decision.implementation_evidence is not None:
        admitted['implementation_evidence'] = decision.implementation_evidence
        _validate_implementation(sessions._application.registry.get(decision.target),
                                 decision.implementation_evidence, interaction.utterance)
    if decision.embedding_evidence is not None:
        if decision.embedding_evidence not in interaction.utterance:
            raise IntentError('ungrounded_operand')
        admitted['embedding_evidence'] = decision.embedding_evidence

    admitted['context'] = decision.context
    if decision.input_files is not None:
        admitted['input_files'] = list(decision.input_files)
    metadata = (interaction.submission or {}).get('registered_input') or {}
    if metadata and metadata.get('composition') != 'scientific-files.v1':
        admitted['registered_input'] = _serialize(metadata)
    if decision.arguments:
        admitted['arguments'] = [asdict(d) for d in decision.arguments]
    return admitted


def automatic_coordinate_figures(admitted):
    """Keep the legacy automatic plot for generic visualization requests."""
    return 'visualization' in admitted.get('delivery', ()) and admitted.get('visualization') is None


def product_context(interaction, context):
    """Offer named results of the captured base separately from reusable inputs."""
    task = context.task
    drawing = task.get('visualization')
    comparison = task.get('comparison')
    uses = []
    if drawing:
        uses.extend('visualization_' + role for operand, key, role in visualization_operands(drawing)
                    if operand[key] == 'new')
    if comparison and 'new' in (comparison['left'], comparison['right']):
        uses.append('comparison_result')
    return dict(task, product_uses=list(dict.fromkeys(uses)))


def planned_outputs(work, task, plan, registry):
    """Realize only planned scientific products against prepared operations."""
    from agent.orchestration.registry import scientific_products
    from agent.tools.analysis.cell_result import planned_coordinates
    steps = {s.step_id: s for s in plan.steps}
    selections = []
    coordinate_plot = task.get('visualization', {}).get('kind') == 'coordinate_plot'
    for product in work['products']:
        if product['step_id'] not in steps:
            continue
        if 'output_key' in product:
            selections.append(OutputSelection(**product))
            continue
        step = steps[product['step_id']]
        outputs = scientific_products(registry.get(step.tool_name), step.arguments)
        if product['product'] not in outputs:
            from agent.orchestration.planner import PlannerError
            raise PlannerError('PLANNER_OUTPUT_INVALID', 'This operation cannot supply the selected product.',
                               diagnostic_fields=dict(step_id=step.step_id))
        uses = tuple(role for role in product['use'] if role in task['product_uses'])
        if 'visualization_coordinates' in uses and (product['product'] != 'dataset' or not planned_coordinates(
                step.tool_name, step.arguments, include_tsne=coordinate_plot)):
            from agent.orchestration.planner import PlannerError
            raise PlannerError('PLANNER_OUTPUT_INVALID', 'This operation cannot supply the selected layout.',
                               diagnostic_fields=dict(step_id=step.step_id))
        selections.append(OutputSelection(product['name'], step.step_id, outputs[product['product']], uses))
    remaining = [op for op in work['operations'] if op['status'] != 'succeeded' and op['step_id'] not in steps]
    if remaining:
        # Persist the exact producer ports consumed across the clarification.
        for op in remaining:
            for source in op['sources']:
                upstream = steps.get(source.get('step_id'))
                if upstream is None:
                    continue
                tool = registry.get(upstream.tool_name)
                ports = [port for port in tool.semantic_planning.producer_ports
                         if not source.get('source_port') or port.name == source.get('source_port')]
                for port in ports:
                    field = port.members[0].field_name
                    if not any(s.step_id == upstream.step_id and s.output_key == field for s in selections):
                        selections.append(OutputSelection(upstream.step_id + ' · ' + port.name, upstream.step_id, field))
        return tuple(selections)
    if not selections:
        raise ValueError('No requested product remains in the prepared plan.')
    for use in task['product_uses']:
        members = [s.step_id for s in selections if use in selection_uses(s)]
        multiple = coordinate_plot and use == 'visualization_coordinates'
        if not members or len(members) != (len(set(members)) if multiple else 1):
            raise ValueError('The prepared plan cannot supply the requested presentation.')
    return tuple(selections)


def execute(sessions, interaction, admitted, *, calls, work, delivery, state, effective, workspace):
    from agent.orchestration.planner import PlannerError
    from agent.orchestration.planning_diagnostics import PlanningDiagnosticStage
    from agent.schemas import ErrorCategory
    from .turns import _update, TurnOutcome
    from .local_resources import LocalResourceAdmission, ResourceAdmissionError
    app = sessions._application
    sid = sessions._interaction_session_id
    selected = 'selected_candidate' in admitted
    state = state or sessions.load(sid)
    interaction = next(i for i in state.interactions if i.turn_id == interaction.turn_id)
    interaction = replace(interaction, admitted=admitted)
    submission = execution_submission(interaction)
    from agent.orchestration.semantic_compiler import submission as make_submission
    plan = make_submission(effective, calls, app.runtime.planner.name)
    resources = LocalResourceAdmission(app._workspace, registry=app.registry)
    registered = submission and "registered_input" in submission
    def select_outputs(plan):
        try:
            return planned_outputs(work, delivery, plan, app.registry)
        except PlannerError:
            raise
        except (KeyError, ValueError) as exc:
            raise PlannerError('PLANNER_OUTPUT_INVALID', 'The prepared plan cannot deliver the selected products.',
                category=ErrorCategory.INTERNAL_AGENT_ERROR,
                diagnostic_stage=PlanningDiagnosticStage.OUTPUT_SELECTION,
                diagnostic_reason_code='invalid_model_response') from exc


    def accept(plan, selections):
        if selected:
            from .guidance_selection import execution_context
            try:
                execution_context(sessions, sessions.load(sid), interaction, admitted)
            except IntentError as exc:
                raise PlannerError('INTERACTIVE_REFERENCE_INVALID', 'The selected scientific context changed.',
                                   category=ErrorCategory.USER_INPUT_ERROR) from exc

        try:
            if registered:
                resources.validate_plan(submission, plan)
            from agent.tools._file_identity import checked_file
            checked = set()
            seen = set()
            direct = {p['source_path']:p for p in admitted.get('source_pins', ())}
            from agent.schemas.orchestration import argument_items
            for step in plan.steps:
                try:
                    pins = [direct[v] for _, _, v in argument_items(step.arguments) if isinstance(v, str) and v in direct]
                    for members in admitted.get('file_inputs', {}).get(step.step_id, {}).values():
                        pins.extend(members)
                    for pin in pins:
                        identity = pin['source_path'], pin['source_sha256']
                        if identity not in checked:
                            checked_file(*identity)
                            checked.add(identity)
                        key = pin.get('resource_id')
                        if key is None or key in seen:
                            continue
                        if pin.get('shared'):
                            from .shared_resources import object_member
                            current = object_member(reference_owner.library.get(key))['record_sha256']
                        else:
                            actual = resources.load(key)
                            if actual.session_id not in (None, sid):
                                raise ResourceAdmissionError('LOCAL_RESOURCE_INTEGRITY_INVALID')
                            current = actual.record_sha256
                        if current != pin['record_sha256']:
                            raise ResourceAdmissionError('LOCAL_RESOURCE_INTEGRITY_INVALID')
                        seen.add(key)
                except (KeyError, ValueError, OSError, ResourceAdmissionError) as exc:
                    raise PlannerError('LOCAL_RESOURCE_INTEGRITY_INVALID', 'A selected input changed before execution.',
                        category=ErrorCategory.RESOURCE_ERROR, diagnostic_fields=dict(step_id=step.step_id)) from exc
        except ResourceAdmissionError as exc:
            raise PlannerError(exc.code, exc.message, category=ErrorCategory.RESOURCE_ERROR) from exc

        def link(state):
            captured = next(i for i in state.interactions if i.turn_id == interaction.turn_id)
            if (state.generation != captured.base_generation or captured.status != 'admitted'
                    or state.active_revision_id != captured.base_revision_id):
                raise SessionConflictError('Scientific submission context changed.')
            from .scientific_task import reserve
            state = reserve(state, captured, plan, effective.request_id + ':run')
            if any(t.turn_id == interaction.turn_id for t in state.turns):
                raise SessionConflictError('Turn already submitted.')
            turn = SessionTurn(interaction.turn_id, interaction.base_revision_id, interaction.base_generation,
                effective.request_id, digest(effective.to_dict()), effective.request_id + ':run', 'linked', tuple(selections))
            return replace(state, turns=state.turns+(turn,), interactions=tuple(
                replace(i, status='submitted') if i.turn_id == interaction.turn_id else i
                for i in state.interactions))
        sessions._store._update(sid, link)

    from agent.orchestration.executor import execution_input_guard
    def guard(step, arguments):
        from agent.tools._file_identity import checked_file
        from agent.schemas.orchestration import argument_items
        paths = {v for _,_,v in argument_items(arguments) if isinstance(v,str)}
        for pin in admitted.get('source_pins', ()):
            if pin['source_path'] in paths:
                checked_file(pin['source_path'],pin['source_sha256'])
        pins = admitted.get('file_inputs', {}).get(step.step_id, {})
        for name, files in pins.items():
            actual = arguments[name]
            for pin in files:
                value = actual[pin['index']] if 'index' in pin else actual
                if value != pin['source_path']:
                    raise ResourceAdmissionError('MULTI_INPUT_SOURCE_MISMATCH')
                checked_file(value, pin['source_sha256'])
    from .shared_resources import scientific_resource_scope
    reference_owner = getattr(sessions, '_reference_resources', None)
    from agent.orchestration.prior_outputs import session_runs, prior_output_store
    from agent.orchestration.executor import retain_plan_outputs
    with (prior_output_store(app.run_store),session_runs(t.run_id for t in state.turns if t.run_id),
          scientific_resource_scope(None if reference_owner is None else reference_owner.library),
          execution_input_guard(guard)):
        try:
            selections = select_outputs(plan)
            plan = retain_plan_outputs(plan, selections)
            with app.runtime.executor.preflight_submission(plan) as validation:
                if not validation.passed:
                    error = validation.error
                    if error is None:
                        raise PlannerError('PLAN_PREFLIGHT_FAILED', 'Execution preflight did not pass.')
                    raise PlannerError(error.code, error.message, category=error.category,
                                       diagnostic_fields=dict(step_id=error.step_id))
                accept(plan, selections)
                result = app._execute(workspace, app.runtime.run_prepared, effective, plan,
                                      automatic_coordinates=automatic_coordinate_figures(delivery))
        except PlannerError as exc:
            if exc.diagnostic_fields.get('step_id'):
                raise
            from .interactive_schemas import ClientError
            _update(sessions, interaction.turn_id, status='failed')
            return TurnOutcome('execute', 'failed', text=str(exc), error=ClientError(exc.code, str(exc)))
    state = sessions.load(sid)
    if any(t.turn_id == interaction.turn_id for t in state.turns):
        try:
            state = sessions._record_result(sid, interaction.turn_id, result, captured=state)
        except ResourceAdmissionError as exc:
            return TurnOutcome('execute', 'failed', text=exc.message, error=exc.error)
        if state.turn(interaction.turn_id).status in {'linked', 'ready'}:
            state = sessions.recover(sid, interaction.turn_id)
        return completion_outcome(state, interaction.turn_id, error=result.error)
    error = result.error or next(iter(result.run_result.errors), None)
    _update(sessions, interaction.turn_id, status='failed')
    return TurnOutcome('execute', 'failed', error=error,
        text=error.message if error is not None else
        'The scientific execution request could not form a valid plan from the supplied inputs.')


def completion_outcome(state, turn_id, *, error=None):
    """Render the persisted completion, including explicit post-crash recovery."""
    from .turns import TurnOutcome
    turn = state.turn(turn_id)
    status = turn.status
    interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
    origin = None if interaction is None else delivery_source(state, interaction)[1]
    delivery = () if origin is None else (origin.admitted or {}).get('delivery', ())
    limitation = ((' Requested post-run ' + ', '.join(delivery)
        + ' is recorded but is not fulfilled by this execution response.') if delivery else '')
    unfulfilled = () if origin is None else (origin.admitted or {}).get('unfulfilled', ())
    if unfulfilled:
        limitation += ' Requirements not fulfilled by this execution: ' + '; '.join(unfulfilled) + '.'
    return TurnOutcome('execute', status,
        text=('Accepted scientific results are available.' if status in {'activated', 'stale'}
              else 'Scientific execution status: ' + status + '.') + limitation, error=error)
