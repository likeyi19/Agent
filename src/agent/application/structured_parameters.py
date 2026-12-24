"""Structured researcher settings on the existing declaration and plan owners.

Registry ports identify arguments. Native catalogs identify kwargs. Recorded execution values may be displayed; native defaults and scientific
validity remain with the tools. There is no separate settings history.
"""
from dataclasses import replace
from collections.abc import Mapping

from agent.schemas.orchestration import _serialize
from agent.orchestration.native_parameters import declaration_input
from agent.tools.analysis.native_clustering import TARGET_PARAMETERS
from agent.tools.analysis.target_cluster_count import CANDIDATE_SOURCE, DEFAULTS as TARGET_DEFAULTS, TARGET_FIELDS
from .turn_decisions import ExplicitArgument, IntentError, ScalarChoiceArgument, argument_identity


def pending_slots(interaction, registry=None):
    """The same field identities for pre-plan and native-discovered questions."""
    failure = (interaction.prerequisite or {}).get('native_failure')
    if failure is not None:
        if registry is None:
            from agent.orchestration.registry import build_default_tool_registry
            registry = build_default_tool_registry()
        return parameter_slots(registry, interaction.admitted['tool'], [dict(tool='run_episcanpy',
            native_function=failure['function_name'], argument='kwargs', member='num_clusters')])
    return (interaction.admitted or {}).get('parameter_slots')


def parameter_slots(registry, target, requests):
    """Project pending fields from the same Registry and declaration scopes.

    These are question identities, not parameter values or a second catalog.
    """
    from .dialogue_execution import _parameter_input
    from .session_state import digest
    slots = {}
    for request in requests:
        row = dict(tool=target, argument=request) if isinstance(request, str) else {
            k: v for k, v in _serialize(request).items() if v is not None and k != 'evidence'}
        if set(row) - {'tool', 'argument', 'native_function', 'port', 'source', 'member'}:
            raise IntentError('invalid_parameter_value')
        member = row.pop('member', None)
        d = ExplicitArgument(**row, value=None)
        ordinary, spec = _parameter_input(registry, d.tool, d.argument)
        declaration_input(registry, d, ordinary)
        if member is not None:
            native = registry.get(d.tool).native_functions
            allowed = (dict(native.functions).get(d.native_function, ()) if native is not None
                       else dict(spec.planning.conversational_members))
            if d.argument != 'kwargs' or member not in allowed:
                raise IntentError('invalid_parameter_value')
            row['member'] = member
        key = 'parameter.value_' + digest(row)[:16]
        slots[key] = row
    if not 1 <= len(slots) <= 8:
        raise IntentError('invalid_prerequisite')
    return slots


def missing_slots(registry, slots, values):
    missing = []
    for handle, row in slots.items():
        key = input_key(registry, {k:v for k,v in row.items() if k != 'member'} | {'value': None})
        effective = values
        if row.get('native_function') is None:
            from agent.orchestration.native_parameters import prerequisite_inputs
            effective = prerequisite_inputs(registry.get(row['tool']), values) or values
        if key not in effective or 'member' in row and row['member'] not in effective[key]:
            missing.append(handle)
    return sorted(missing)


def validate_slot_answers(slots, arguments):
    """A local answer may fill only its captured operation/source/member."""
    from dataclasses import asdict
    for declaration in arguments:
        row = asdict(declaration)
        candidates = [slot for slot in slots.values() if all(slot.get(k) == row.get(k)
            for k in ('tool', 'argument', 'port', 'source'))
            and (slot.get('native_function') is None or slot['native_function'] == row.get('native_function'))]
        if not candidates:
            raise IntentError('invalid_reference')
        if any('member' not in slot for slot in candidates):
            continue
        supplied = (set(declaration.value) if isinstance(declaration, ExplicitArgument)
                    else {m.name for m in getattr(declaration, 'members', ())})
        if not supplied or supplied - {slot['member'] for slot in candidates}:
            raise IntentError('invalid_reference')


def shadowed_arguments(arguments, explicit, *, utterance=None):
    """Discard model duplicates while preserving a grounded numeric disagreement."""
    remaining = []
    for row in arguments:
        matches = [s for s in explicit if all(row.get(k) == s.get(k)
                   for k in ('tool', 'argument', 'native_function', 'port', 'source'))]
        if not matches:
            remaining.append(row)
        elif utterance is not None and _grounded_numeric_conflict(row, matches, utterance):
            remaining.append(row)
        elif row.get('members'):
            keys = {k for s in matches for k in s['value']} if row['argument'] == 'kwargs' else set()
            members = [m for m in row['members'] if m['name'] not in keys]
            if members:
                remaining.append(dict(row, members=members))
    return remaining


def _grounded_numeric_conflict(row, settings, utterance):
    from agent.orchestration.registry import build_default_tool_registry
    from .dialogue_execution import _parameter_input
    from .turn_decisions import _scientific_arguments, admit_scientific_argument, ground_registered_argument
    registry = build_default_tool_registry()
    try:
        _, spec = _parameter_input(registry, row['tool'], row['argument'])
        if not spec.planning.is_direct_scientific_parameter or not set(spec.accepted_types) & {int, float}:
            return False
        grounded = ground_registered_argument(row, utterance, registry)
        declaration, = _scientific_arguments([grounded])
        value = admit_scientific_argument(declaration, utterance, spec)
    except IntentError:
        return False
    return any(value != setting['value'] for setting in settings)


def declarations(rows, registry):
    from .dialogue_execution import _bind_arguments
    result = tuple(ExplicitArgument(**_serialize(row)) for row in rows)
    from .turn_decisions import _validate_arguments
    _validate_arguments(result)
    _bind_arguments(registry, '', {}, result)
    for d in result:
        if registry.get(d.tool).native_functions is not None and d.native_function is None:
            raise ValueError('Select the native function for this parameter.')
    return result


def resolve_sources(rows, binding):
    """Lower exact browser file identities into this capture's existing source roles."""
    resolved = []
    for row in rows:
        row = _serialize(row)
        if row.get('resource_id') is not None:
            matches = [] if binding is None else [i for i, member in enumerate(binding.members)
                                                  if member['resource_id'] == row['resource_id']]
            if len(matches) != 1:
                raise IntentError('invalid_reference')
            source = 'source.' + str(matches[0])
            if row.get('source') is not None and row['source'] != source:
                raise IntentError('invalid_reference')
            row['source'] = source
        resolved.append(row)
    return resolved


def artifact_reference_as_resource(declaration, interaction, *, selected_results=()):
    """Distinguish a language reference to a selected artifact from a named resource."""
    from .turn_decisions import ScopedArgument
    if interaction is None or not isinstance(declaration, ScopedArgument):
        return False
    field = declaration.argument
    if field not in ('model_resource_id', 'reference_model_resource_id'):
        return False
    submission = interaction.submission or {}
    model_selected = field == 'model_resource_id' and (submission.get('execution_inputs') or {}).get('trained_model_path')
    if not (model_selected or selected_results or submission.get('selected_results')):
        return False
    # ScientificResourceLibrary issues 56 hex digits per entry and also accepts
    # the named EpiAgent classifiers. An explicitly named parameter stays exact,
    # including an invalid ID, so its scientific owner can report the conflict.
    import re
    from .shared_resources import EPIAGENT_CLASSIFIER_SCOPES
    literal = declaration.literal.strip("\"'“”‘’`")
    assigned = re.search(rf"\b{field}\s*[=:]\s*[\"'“‘`]?$", interaction.utterance[:declaration.start].rstrip())
    return not (assigned or re.fullmatch('[0-9a-f]{56}', literal) or literal in EPIAGENT_CLASSIFIER_SCOPES)


def merge_decision(decision, interaction, registry):
    """Bind researcher settings before building Planner request inputs."""
    if hasattr(decision, 'arguments'):
        arguments = tuple(d for d in decision.arguments if not artifact_reference_as_resource(
            d, interaction, selected_results=getattr(decision, 'input_results', ())))
        if arguments != decision.arguments:
            decision = replace(decision, arguments=arguments)
    rows = (interaction.submission or {}).get('parameter_overrides', ())
    if not rows:
        return decision
    from .dialogue_execution import captured_input_group
    binding = captured_input_group(interaction)
    rows = resolve_sources(rows, binding)
    explicit = declarations(rows, registry)
    if not hasattr(decision, 'arguments'):
        raise IntentError('unsupported_intent')
    previous = tuple(d for d in decision.arguments if not isinstance(d, ExplicitArgument))
    return replace(decision, arguments=previous + explicit)


def requirement_scope(row):
    return {k:row[k] for k in ('tool', 'argument', 'native_function', 'step_id', 'port', 'source', 'member')
            if row.get(k) is not None}


def _declaration_offers(row):
    """Address a supplied value by its scientific scope, including individual native keywords."""
    from .session_state import digest
    scope = requirement_scope(row)
    if row['argument'] == 'function_name':
        scope['native_function'] = row['value']
    members = ()
    if row['argument'] == 'kwargs':
        members = row.get('value') or [m['name'] for m in row.get('members', ())]
    for member in members or (None,):
        item = scope if member is None else dict(scope, member=member)
        yield 'declaration.' + digest(item)[:20], item


def applicable_argument(row, withdrawn):
    """Keep the original declaration or its surviving, still grounded keyword members."""
    removed = {item.get('member') for key, item in _declaration_offers(row) if key in withdrawn}
    if not removed:
        return row
    if None in removed:
        return None
    if 'value' in row:
        value = {k:v for k,v in row['value'].items() if k not in removed}
        return dict(row, value=value) if value else None
    members = [m for m in row['members'] if m['name'] not in removed]
    return dict(row, members=members) if members else None


def pending_requirements(previous, interactions):
    """Offer scientific scopes without private input values or paths."""
    from .dialogue_execution import _parameter_records
    from .preparation_state import active_answers
    admitted = previous.admitted
    offers = {}
    if admitted.get('implementation_evidence'):
        offers['implementation'] = dict(tool=admitted['tool'], package=admitted['implementation_evidence'])
    for index, row in enumerate(admitted.get('requested_parameters', ())):
        offers[f'field.{index}'] = (dict(tool=admitted['tool'], argument=row) if isinstance(row, str)
                                    else requirement_scope(row))
    for record in _parameter_records(admitted, interactions, interaction=previous):
        for row in record.get('arguments', ()):
            offers.update(_declaration_offers(row))
    for answer, requirement in active_answers(interactions, previous.preparation):
        if answer['kind'] == 'scalar':
            offers[answer['requirement_id']] = dict(requirement_scope(answer), tool=requirement['tool_name'],
                                                    native_function=requirement['native_function'])
    return offers


def withdraw_requirements(admitted, previous, interactions, withdrawn):
    """Apply the interpreted delta to the continuing admission. Preserve prior evidence."""
    from agent.orchestration.historical_evaluation import declaration_registry
    from .dialogue_execution import parameter_record_owners, _bind_arguments
    from .preparation_state import argument_origin
    from .turn_decisions import _scientific_arguments

    if 'implementation' in withdrawn:
        admitted.pop('implementation_evidence')
    if 'requested_parameters' in admitted:
        admitted['requested_parameters'] = [row for i, row in enumerate(admitted['requested_parameters'])
                                            if f'field.{i}' not in withdrawn]
    if not any(key.startswith('declaration.') for key in withdrawn):
        return
    registry = declaration_registry()
    # One flat request input may represent several declarations. Rebuild only
    # affected ports from surviving declarations with their own grounding text.
    affected = set()
    survivors = []
    for record, owner in parameter_record_owners(previous.admitted, interactions, interaction=previous):
        for row in record.get('arguments', ()):
            key = input_key(registry, dict(requirement_scope(row), value=None))
            kept = applicable_argument(row, withdrawn)
            if kept is not row:
                affected.add(key)
            if kept:
                survivors.append((key, kept, owner))
    if 'arguments' in admitted:
        admitted['arguments'] = [kept for row in admitted['arguments']
                                 if (kept := applicable_argument(row, withdrawn)) is not None]
    for key in affected:
        admitted['inputs'].pop(key, None)
    for key, row, owner in reversed(survivors):
        if key in affected:
            source = argument_origin(interactions, owner)
            values = _bind_arguments(registry, source.utterance, {}, _scientific_arguments([_serialize(row)]))
            if row['argument'] == 'kwargs':
                admitted['inputs'].setdefault(key, {}).update(values[key])
            else:
                admitted['inputs'].update(values)


def bound_records(admitted, interactions, registry, *, current_utterance=None, interaction=None):
    """One plan binding projection for UI values and admitted language values.

    Language evidence stays in its original declaration; this transient view is
    consumed by the existing prepared-plan binder, never saved as UI input.
    """
    from .dialogue_execution import parameter_record_owners, _parameter_input
    from .turn_decisions import _scientific_arguments, admit_scientific_argument
    records = parameter_record_owners(admitted, interactions, interaction=interaction)
    structured = {}
    for record, _ in records:
        for row in record.get('arguments', ()):
            if row.get('origin') == 'structured':
                key = argument_identity(ExplicitArgument(**_serialize(row)))
                structured.setdefault(key, _serialize(row))
    rows = list(structured.values())
    fields = ('tool', 'argument', 'native_function', 'port', 'source', 'step_id')
    explicit = {tuple(row.get(k) for k in fields): row['value'] for row in rows}
    found = set()
    for record, original in records:
        from .preparation_state import argument_origin
        original = argument_origin(interactions, original)
        source = record
        while source.get('scope_selection'):
            original = next(i for i in interactions if i.turn_id == source['scope_selection'])
            source = original.admitted
        for declaration in _scientific_arguments(_serialize(record.get('arguments', ()))):
            if artifact_reference_as_resource(declaration, original, selected_results=source.get('input_results', ())):
                continue
            if isinstance(declaration, ExplicitArgument) or declaration.argument == 'function_name':
                continue
            scope = {k:getattr(declaration,k) for k in ('tool','argument','native_function','port','source','step_id')
                     if getattr(declaration,k,None) is not None}
            _, spec = _parameter_input(registry, declaration.tool, declaration.argument)
            if scope.get('source') and not scope.get('port'):
                scope['port'] = spec.planning.observation_source
            identity = tuple(scope.get(k) for k in fields)
            if identity in found or (identity in explicit and (
                    not spec.planning.is_direct_scientific_parameter or not set(spec.accepted_types) & {int, float})):
                continue
            utterance = original.utterance if original is not None else current_utterance
            if utterance is None:
                # A pure plan assertion has no utterance owner; its already
                # admitted inputs still provide the exact function-scoped value.
                value = record['inputs'][input_key(registry, scope | {'value': None})]
            elif spec.planning.observation_source and isinstance(declaration, ScalarChoiceArgument):
                value = declaration.value
            else:
                recorded = record.get('inputs', {}).get(input_key(registry, scope | {'value': None}))
                value = admit_scientific_argument(declaration, utterance, spec, recorded_value=recorded)
            found.add(identity)
            if identity not in explicit or value != explicit[identity]:
                rows.append(scope | {'value': _serialize(value)})
    return rows


def parameter_projection(admitted, interactions, registry, *, interaction=None, rows=None):
    """Project explicit declarations and task-bound answers from one clarification history."""
    if rows is None:
        rows = bound_records(admitted, interactions, registry, interaction=interaction,
            current_utterance=None if interaction is None else interaction.utterance)
    member_scopes = {}
    prepared = ()
    if interaction is not None and interaction.preparation is not None:
        from .preparation_state import active_answers, candidate_for
        record = interaction.preparation
        answers = active_answers(interactions, record, bindings_only=True)
        prepared = prepared_values(answers, registry)
        member_scopes = {requirement['step_id']: answer['value'] for answer, requirement in answers
                         if answer['kind'] == 'scope' and answer['member'] is not None}
        correction_turns = {i.turn_id for i in interactions if (i.submission or {}).get(
            'clarification_choice', {}).get('handle', '').endswith('.correct')}
        replacements = {(answer['step_id'], requirement['tool_name'], answer['argument'], requirement['native_function'])
                        for answer, requirement in answers
                        if answer['kind'] == 'scalar' and (
                            requirement.get('applicability', {}).get('training_review')
                            or requirement.get('applicability', {}).get('incompatible_method')
                            or requirement.get('applicability', {}).get('coordinate_conflict')
                            or answer['answering_interaction'] in correction_turns)}
        if replacements:
            candidate = candidate_for(interactions, record)
            def replaced(row):
                step_id = row.get('step_id')
                if step_id is None:
                    matches = [step.step_id for step in candidate.steps if step.tool_name == row['tool']]
                    if len(matches) == 1:
                        step_id = matches[0]
                return (step_id, row['tool'], row['argument'], row.get('native_function')) in replacements
            rows = [row for row in rows if not replaced(row)]
    from agent.tools.data.scatac_reference import canonical_species
    from agent.orchestration.native_parameters import kwarg_scope_id
    projected = []
    for row in rows:
        value = effective_value(row, rows, admitted['inputs'], registry)
        if row['tool'] == 'annotate_scATAC_cell_types' and row['argument'] == 'species':
            value = canonical_species(value) or value
        entry = dict(row, input_name=input_key(registry, row), value=value)
        if (row['argument'] == 'kwargs' and registry.get(row['tool']).native_functions is not None
                and not row.get('native_function') and not row.get('step_id') and value):
            # The request input may contain members owned by separate calls.
            # Give each member the same exact-consumer binding as a scalar.
            for member, item in value.items():
                setting = dict(entry, value={member: item})
                if (step := member_scopes.get(kwarg_scope_id(setting))) is not None:
                    setting['step_id'] = step
                projected.append(setting)
        else:
            projected.append(entry)
    return tuple(projected), prepared


def scalar_bindings(prepared, history):
    """Only direct answers enter the compiler. Resource owners apply their own settings."""
    direct = {(a['step_id'], a['argument']) for a, _ in history
              if a['kind'] == 'scalar' or (a['kind'] == 'resource'
              and a['value'].get('argument') == a['argument'] and 'value' in a['value'])}
    bound = {}
    for row in prepared:
        if (row['step_id'], row['argument']) in direct:
            bound.setdefault(row['step_id'], {})[row['argument']] = _serialize(row['value'])
    return bound


def prepared_values(answers, registry):
    """Exact task-addressed owner vocabulary, separate from original literals."""
    values = {}
    for answer, requirement in answers:
        # Intake roles/declarations precede candidate selection and retain their
        # own admission validation; only operation parameter answers enter here.
        if answer['kind'] not in ('resource','scalar'):continue
        if answer['kind']=='resource':
            offer=answer['value']
            if isinstance(offer,Mapping) and 'parameter_change' in offer:
                if offer not in requirement.get('offers', ()):
                    raise IntentError('invalid_reference')
                tool = registry.get(requirement['tool_name'])
                for name, value in offer['parameter_change'].items():
                    if name not in tool.optional_arguments or name not in tool.application_inputs:
                        raise IntentError('invalid_reference')
                    if value is not None:
                        tool.optional_arguments[name].validate(name, value)
                    key = (requirement['step_id'], tool.name, requirement['native_function'], name)
                    values[key] = dict(step_id=key[0], tool=key[1], native_function=key[2], argument=name, value=value)
                continue
            if not isinstance(offer,Mapping) or 'value' not in offer:continue
            if offer not in requirement.get('offers',()) or requirement.get('member') is not None:
                raise IntentError('invalid_reference')
            from .dialogue_execution import _parameter_input
            _,spec=_parameter_input(registry,requirement['tool_name'],requirement['argument'])
            if not spec.planning.scientific_parameter:raise IntentError('invalid_reference')
            value=_serialize(offer['value'])
        elif answer['kind']=='scalar':value=_serialize(answer['value'])
        else:continue
        key=(requirement['step_id'],requirement['tool_name'],requirement['native_function'],requirement['argument'])
        member=requirement.get('member')
        row=values.setdefault(key,dict(step_id=key[0],tool=key[1],native_function=key[2],argument=key[3]))
        if member is None:row['value']=value
        else:row.setdefault('value',{})[member]=value
    return tuple(values.values())


def validate_capture(interaction):
    """Every new structured declaration is the exact captured researcher input."""
    if interaction.admitted is None or interaction.admitted.get('kind') == 'clarify' and 'arguments' not in interaction.admitted:
        return
    rows = [row for row in (interaction.admitted or {}).get('arguments', ())
            if row.get('origin') == 'structured']
    captured = (interaction.submission or {}).get('parameter_overrides', ())
    if any(row.get('resource_id') is not None for row in captured):
        from .dialogue_execution import captured_input_group
        captured = resolve_sources(captured, captured_input_group(interaction))
    if _serialize(rows) != _serialize(captured):
        raise ValueError('Structured parameter declaration differs from its submission.')


def input_key(registry, row):
    from .dialogue_execution import _parameter_input
    d = ExplicitArgument(**_serialize(row))
    return declaration_input(registry, d, _parameter_input(registry, d.tool, d.argument)[0])


def matches(plan, row, registry, admitted):
    from agent.orchestration.native_parameters import parameter_matches
    return parameter_matches(plan.steps, row, registry, admitted)


def effective_value(row, rows, inputs, registry):
    key = input_key(registry, row)
    value = _serialize(inputs[key])
    same_input = [r for r in rows if input_key(registry, r) == key]
    if len(same_input) > 1:
        # One Registry source can name several explicitly selected consumers.
        # Keep each consumer's values; never forward a sibling's override.
        if row['argument'] == 'kwargs':
            owned = {k for r in same_input for k in r['value']}
            value = {**{k: v for k, v in value.items() if k not in owned}, **_serialize(row['value'])}
        else:
            value = _serialize(row['value'])
    return value


def bind_plan(plan, rows, inputs, registry, admitted):
    """Bind actual selected operations using their registered semantic arguments."""
    steps = list(plan.steps)
    for row in rows:
        from agent.orchestration.native_parameters import resolved_parameter
        step, value = resolved_parameter(plan.steps,row,registry,admitted,effective_value(row,rows,inputs,registry))
        arguments = dict(step.arguments)
        if row['argument'] == 'kwargs':
            value = {**_serialize(arguments.get('kwargs', {})), **value}
        arguments[row['argument']] = value
        registry.validate_arguments(step.tool_name, arguments)
        steps[steps.index(step)] = replace(step, arguments=arguments)
        plan = replace(plan, steps=tuple(steps))
    return plan


def check_plan(plan, rows, inputs, registry, admitted):
    for row in rows:
        edited = [s.arguments.get('operation_overrides',{}).get(row.get('step_id')) for s in plan.steps
                  if s.tool_name=='annotate_scATAC_cell_types' and row.get('step_id') in s.arguments.get('operation_overrides',{})]
        if edited:
            if len(edited)!=1 or edited[0]['tool_name']!=row['tool'] or edited[0]['function_name']!=row.get('native_function'):
                raise IntentError('invalid_reference')
            actual=_serialize(edited[0]['arguments'].get(row['argument']))
            if (row['argument']=='kwargs' and (not isinstance(actual,dict) or any(actual.get(k)!=v for k,v in row['value'].items()))
                    or row['argument']!='kwargs' and actual!=row['value']):
                raise IntentError('planning_failed')
            continue
        from agent.orchestration.native_parameters import resolved_parameter
        selected, expected = resolved_parameter(plan.steps,row,registry,admitted,effective_value(row,rows,inputs,registry))
        actual = _serialize(selected.arguments.get(row['argument']))
        if row['argument'] == 'kwargs':
            if not isinstance(actual, dict) or any(actual.get(k) != v for k, v in expected.items()):
                raise IntentError('planning_failed')
        elif actual != expected:
            raise IntentError('planning_failed')


def project_species_parameter(registry, tool, name, declared, planned):
    """Use the plan's spelling only for a registered, equivalent species declaration."""
    if (declared != planned and name in ('species', 'reference_species')
            and name in registry.get(tool).application_inputs):
        from agent.tools.data.scatac_reference import species_match
        if species_match(planned, declared):
            return planned
    return declared


def assert_parameter_projection(plan, rows, registry, admitted, *, prepared_values=()):
    """Final admission asserts the same rows consumed by compiler binding."""
    from agent.orchestration.native_parameters import resolved_parameter, assert_native_parameter_scopes
    authorized = set()
    for prepared, settings in ((False, rows), (True, prepared_values)):
        for row in settings:
            step, expected = resolved_parameter(plan.steps, row, registry, admitted, row['value'],
                                                prepared_values=() if prepared else prepared_values)
            if (prepared and row['argument'] != 'function_name'
                    and step.arguments.get('function_name') != row.get('native_function')):
                raise IntentError('planning_failed')
            actual=_serialize(step.arguments.get(row['argument']))
            expected = project_species_parameter(registry, step.tool_name, row['argument'], expected, actual)
            if step.tool_name == 'annotate_scATAC_cell_types' and row['argument'] == 'tissue' and actual != expected:
                from agent.tools.analysis.unified_annotation import tissue_scope
                from agent.tools.data.scatac_reference import standardized_scope_mappings
                label = standardized_scope_mappings()['tissues'].get(actual, actual)
                if isinstance(actual, str) and tissue_scope(expected, {actual: label},
                        species=step.arguments.get('species')) == actual:
                    expected = actual
            if (row['argument']=='kwargs' and (not isinstance(actual,dict) or any(actual.get(k)!=v for k,v in expected.items()))
                    or row['argument']!='kwargs' and actual!=expected):
                raise IntentError('planning_failed')
            authorized.add((step.step_id, row['argument']))
    assert_native_parameter_scopes(plan.steps, (*rows, *prepared_values), registry, admitted)
    return authorized


def catalog(registry, tool_name=None, function=None):
    """Transient view of Registry descriptions and installed native signatures."""
    from .dialogue_execution import scientific_parameters
    names = [tool_name] if tool_name else registry.names()
    tools = []
    parameters = scientific_parameters(registry, names)
    for name in names:
        tool = registry.get(name)
        specs = {**tool.required_arguments, **tool.optional_arguments}
        rows = []
        for parameter in parameters:
            if parameter['tool'] != name or parameter['argument'] in ('kwargs', 'function_name'):
                continue
            spec = specs[parameter['argument']]
            row = dict(parameter, types=[kind.__name__ for kind in spec.accepted_types])
            if spec.minimum is not None:
                row['minimum'] = spec.minimum
            rows.append(row)
        functions = [] if tool.native_functions is None else list(dict(tool.native_functions.functions))
        item = dict(tool=name, functions=functions, parameters=rows)
        if function is not None:
            if function not in functions:
                raise ValueError('Choose a registered native function.')
            spec = tool.optional_arguments['kwargs']
            descriptions = dict(spec.planning.conversational_members)
            metadata = ({} if tool.native_functions.parameter_metadata is None else
                        tool.native_functions.parameter_metadata(function))
            kwargs = []
            for key in dict(tool.native_functions.functions)[function]:
                row = dict(argument=key, description=descriptions.get(key, 'Native ' + key), types=[])
                row.update(metadata.get(key, {}))
                if 'editor_types' in row:
                    row['types'] = row.pop('editor_types')
                if 'editor_choices' in row:
                    row['choices'] = row.pop('editor_choices')
                kwargs.append(row)
            item['kwargs'] = kwargs
        if rows or functions:
            tools.append(item)
    return tools


def scope_choices(interaction):
    pending = (interaction.admitted or {}).get('parameter_scope')
    if pending is None:
        return ()
    return tuple(dict(handle='step:' + step['step_id'], label=step['step_id'],
        description=step['step_id'] + ' · ' + step['tool_name'] + ' · '
        + step['arguments'].get('function_name', '') + ' · '
        + (step.get('description') or '')) for step in pending['plan']['steps']
        if step['step_id'] in pending['choices'])


def _selected_declaration(rows, scope):
    candidates = [r for r in rows if all(r.get(k) == scope.get(k)
        for k in ('tool','argument','native_function','source','step_id'))
        and (r.get('port') == scope.get('port') or 'mode' in r)]
    if len(candidates) != 1:
        raise IntentError('invalid_reference')
    return candidates[0]


def validate_scope(interaction, preceding):
    source = next(i for i in preceding if i.turn_id == interaction.admitted['scope_selection'])
    choice = interaction.submission['clarification_choice']
    pending = source.admitted['parameter_scope']
    expected = _serialize(source.admitted)
    expected.pop('parameter_scope')
    row = _selected_declaration(expected['arguments'], pending['argument'])
    row['step_id'] = choice['handle'][5:]
    expected.update(request_id=interaction.admitted['request_id'], scope_selection=source.turn_id,
                    native_plan=_serialize(pending['plan']))
    expected['native_plan']['request_id'] = expected['request_id']
    prepared_fields = {'native_plan', 'native_planning_trace', 'native_resource_bindings', 'parameter_scope'}
    actual_core = {k: v for k, v in _serialize(interaction.admitted).items() if k not in prepared_fields}
    expected_core = {k: v for k, v in expected.items() if k not in prepared_fields}
    if (source != preceding[-1] or source.base_generation != interaction.base_generation
            or source.base_revision_id != interaction.base_revision_id
            or choice['question_turn_id'] != source.turn_id
            or choice['handle'] not in {r['handle'] for r in scope_choices(source)}
            or actual_core != expected_core):
        raise ValueError('Selected parameter step differs from its captured plan.')


def interaction_options(sessions, state):
    """Offer exact existing result/source identities for an ordinary request."""
    from .turn_context import snapshot, result_groups, result_reference
    from .scientific_dialogue import capture
    captured = snapshot(sessions, state)
    captured['dialogue'] = capture(sessions, state, captured, None)
    results = []
    produced = {(r.revision_id, o.name) for r in state.revisions for o in r.outputs if o.run_id == r.run_id}
    for group in result_groups(captured, state):
        item = group['canonical']
        if (item['revision_id'], item['output_name']) not in produced:
            continue
        identity = {k: group['canonical'][k] for k in ('revision_id', 'output_name', 'accepted_step_sha256')}
        results.append(dict(identity=identity, reference=result_reference(sessions, state, identity),
            tool=group['canonical']['tool'], current=identity['revision_id'] == state.active_revision_id))
    return dict(generation=state.generation, results=results)


def selected_groups(captured, state, selections):
    from .turn_context import result_groups
    groups = result_groups(captured, state)
    result = []
    for selection in selections:
        matches = [g for g in groups if all(g['canonical'][k] == value for k, value in selection.items())]
        if len(matches) != 1 or matches[0] in result:
            raise IntentError('invalid_reference')
        result.extend(matches)
    return result


def accepted_analysis(sessions, session_id, revision_id):
    """Read the selected Revision's actual accepted plan, never Registry inventory."""
    state = sessions.load(session_id)
    revision = next((r for r in state.revisions if r.revision_id == revision_id), None)
    if revision is None:
        raise ValueError('Unknown accepted analysis.')
    sessions._validate_revision(revision)
    run = sessions._application.run_store.load(revision.run_id)
    return state, revision, run


def operation_arguments(step):
    """Return the accepted arguments for this step, including a fused terminal."""
    arguments = step.resolved_arguments or {}
    if 'continuous_operations' not in arguments:
        return arguments
    # The outer arguments belong to the unit entry. Only the member with this
    # checkpoint's identity supplies the terminal operation's own arguments.
    return next((row for row in arguments['continuous_operations']
                 if row.get('step_id') == step.step_id), {})


def recorded_native_kwargs(step, *, recorded=None):
    """Actual accepted kwargs, including defaults recorded by the native worker."""
    if recorded is None:
        recorded = _serialize(step.result.get('parameters', {}))
    effective = recorded.get('effective_native_parameters', {}) if isinstance(recorded, dict) else {}
    return {**_serialize(operation_arguments(step).get('kwargs', {})), **effective}



def annotation_operations(run, store, registry, *, hierarchies=None):
    """Actual accepted children of this selected result, keyed by branch and operation."""
    from agent.tools.analysis.hierarchical_annotation import read_evidence as read
    from agent.schemas.prior_output import PriorOutputBinding
    from agent.orchestration.prior_outputs import validate_binding
    from .session_state import digest
    result = {}
    for parent in run.steps:
        if parent.tool_name != 'annotate_scATAC_cell_types' or parent.result is None or not parent.verification or not parent.verification.passed:
            continue
        hierarchy = read(parent.result['hierarchy_path'], parent.result['hierarchy_sha256'])
        if hierarchies is not None:
            hierarchies[parent.step_id] = hierarchy
        if 'marker_reference' not in hierarchy:
            continue
        for operation in hierarchy['operations']:
            binding = PriorOutputBinding(**operation['binding'])
            child = validate_binding(binding, store=store, registry=registry)
            if _serialize(child.result) != operation['native_result']:
                raise ValueError('Selected annotation child differs from accepted evidence')
            native = operation['native_result']
            branch = operation['branch_id']
            members = [(operation['operation_id'], child)]
            if 'scientific_operations' in native:
                arguments = _serialize(child.resolved_arguments)
                successors = arguments.pop('continuous_operations')
                arguments.pop('local_peaks')
                members = [
                    (args['function_name'], replace(child, resolved_arguments=args, result=record))
                    for args, record in zip([arguments, *successors], native['scientific_operations'], strict=True)]
            for operation_id, member in members:
                handle = parent.step_id + '.child.' + digest(dict(branch=branch, operation=operation_id))[:32]
                result[handle] = dict(parent_step_id=parent.step_id, branch_id=branch,
                    operation_id=operation_id, run_id=binding.run_id, step=member)
    return result

def result_parameters(sessions, session_id, revision_id):
    state, revision, run = accepted_analysis(sessions, session_id, revision_id)
    registry = sessions._application.registry
    steps = []
    hierarchies = {}
    children = annotation_operations(run, sessions._application.run_store, registry, hierarchies=hierarchies)
    populations = {(parent_id, branch['branch_id']): {
        'level': branch['level'], 'cluster': branch['cluster'],
        'label': (branch.get('reportable') or {}).get('label'),
    } for parent_id, hierarchy in hierarchies.items() for branch in hierarchy.get('branches', ())}
    executed = list(run.steps) + [replace(row['step'],step_id=handle) for handle,row in children.items()]
    for step in executed:
        if step.result is None or step.verification is None or not step.verification.passed:
            continue
        arguments = _serialize(operation_arguments(step))
        function = arguments.get('function_name')
        spec = catalog(registry, step.tool_name, function)
        spec = spec[0] if spec else dict(parameters=[])
        recorded = _serialize(step.result.get('parameters', {}))
        native_kwargs = {**arguments.get('kwargs', {}), **recorded.get('effective_native_parameters', {})}
        aliases = set()
        if step.tool_name in {'run_scanpy', 'run_episcanpy', 'run_snapatac2'}:
            aliases = {'use_rep', 'counting_strategy'}.intersection(field['argument'] for field in spec.get('kwargs', ()))
            for name in aliases:
                if arguments.get(name) is not None:
                    native_kwargs.setdefault(name, arguments[name])
        target_parameter = TARGET_PARAMETERS.get((step.tool_name.removeprefix('run_'), function))
        selection = recorded.get('parameter_selection') or {}
        target_search = selection.get('strategy') == 'target_count'
        target_settings = selection.get('settings', {})
        target_source = selection.get('target_source', {})
        target_values = dict(TARGET_DEFAULTS, target_count_source='explicit')
        if target_search:
            target_values.update(target_count_source=target_source['kind'])
            target_values.update({name: target_settings[key] for name, key in zip(
                TARGET_DEFAULTS, ('lower', 'upper', 'max_trials'), strict=True) if key in target_settings})
            if target_source['kind'] == 'reference':
                target_values['target_reference_field'] = target_source['field']
            else:
                target_values['target_cluster_count'] = selection['target_count']
        strategy = (('target_count' if target_search else 'fixed' if target_parameter in arguments.get('kwargs', {})
                     and selection.get('origin') != 'retained_fitted' else
                     arguments.get('parameter_selection', 'native_defaults')) if target_parameter else None)
        from agent.tools.analysis.cell_representation import PT_DECLARATIONS, PT_TRAIN
        fields = []
        for kwarg, rows in ((False, spec['parameters']), (True, spec.get('kwargs', ()))):
            for field in rows:
                name = field['argument']
                if step.tool_name == PT_TRAIN and name in PT_DECLARATIONS:
                    continue  # Result edits operate on the recorded positive list.
                values = (native_kwargs if kwarg
                          else {**arguments,
                                **{k:v for k,v in recorded.items() if k == name and k != 'parameter_selection'},
                                **{k:_serialize(v) for k,v in step.result.items() if k == name}})
                if step.tool_name == 'annotate_scATAC_cell_types':
                    if name not in {'maximum_levels','species','tissue'}:
                        continue
                    hierarchy = hierarchies[step.step_id]
                    values['maximum_levels'] = hierarchy['maximum_levels']
                    if 'marker_reference' in hierarchy:
                        values.update({k: hierarchy['marker_reference'][k] for k in ('species', 'tissue')})
                if not kwarg and target_parameter and name in TARGET_FIELDS | {'parameter_selection', 'target_candidate_trial'}:
                    if name in TARGET_DEFAULTS and target_parameter != 'resolution':
                        continue
                    if name in target_values:
                        values[name] = target_values[name]
                    if name == 'parameter_selection' and strategy != 'fixed':
                        values[name] = strategy
                    if name == 'target_candidate_trial':
                        nearest = selection.get('nearest', ()) if selection.get('status') == 'unmatched' else ()
                        if not nearest:
                            continue
                        field = dict(field, choices=[row['trial'] for row in nearest], target_trials=nearest)
                        values.pop(name, None)
                    if name == 'parameter_selection' and (step.tool_name, function) == ('run_scanpy', 'tl.louvain'):
                        field = dict(field, choices=[v for v in field['choices'] if v != 'asw'])
                elif function and not kwarg and name not in values:
                    continue
                if not kwarg and name == 'target_count_conflict':
                    continue
                # Current installed defaults are not evidence of a past execution.
                field = {k:v for k,v in field.items() if k != 'default_when_omitted'}
                value = values.get(name)
                editable = value is None or isinstance(value, (str, int, float, bool)) or (
                    kwarg and isinstance(value, (list, dict))) or (
                    isinstance(value, list) and (all(isinstance(v, str) for v in value) or
                    all(type(v) in (int, float) for v in value)))
                if step.tool_name == 'annotate_scATAC_cell_types':
                    editable = editable and 'marker_reference_id' in arguments
                if step.tool_name == 'call_scATAC_peaks' and name == 'genome_size_basis':
                    editable = editable and 'effective_genome_size' in arguments
                if step.step_id in children:
                    operation = children[step.step_id]['operation_id']
                    editable = editable and (kwarg or operation != 'activity' and name in {'count_slot','parameter_selection'})
                supplied = (name in arguments.get('kwargs', {}) or name in aliases and arguments.get(name) is not None
                            if kwarg else name in arguments)
                fields.append(dict(field, kwarg=kwarg, recorded=name in values, value=value, editable=editable,
                    supplied=supplied, **({'presentation_alias': True} if not kwarg and name in aliases else {})))
        item = dict(step_id=step.step_id, tool=step.tool_name, native_function=function,
                    parameters=fields, recorded=recorded)
        if strategy is not None and step.step_id not in children:
            item['clustering'] = dict(strategy=strategy, native_parameter=target_parameter,
                selected_value=selection.get('selected_value'), reference=target_source if target_source.get('kind') == 'reference' else None)
        if step.step_id in children:
            child = children[step.step_id]
            item.update({k: v for k, v in child.items() if k != 'step'})
            population = populations.get((child['parent_step_id'], child['branch_id']))
            if population is not None:
                item['population'] = population
        if step.step_id in hierarchies:
            hierarchy = hierarchies[step.step_id]
            interpretation = hierarchy.get('interpretation', {})
            marker = hierarchy.get('marker_reference', {})
            activity = interpretation.get('measurement', {})
            item['context'] = {
                key: value for key, value in dict(
                    method=interpretation.get('method'),
                    marker_reference=marker.get('version'),
                    tissue_context=marker.get('tissue_context'),
                    levels_reached=step.result.get('levels_reached'),
                    activity_function=interpretation.get('activity_function'),
                    activity_use_x=activity.get('effective_parameters', {}).get('use_x'),
                ).items() if value is not None
            }
        steps.append(item)
    return dict(revision_id=revision_id, generation=state.generation, steps=steps)


class ParameterEditUnavailable(ValueError):
    """A recorded operation cannot accept this structured edit."""


def prepare_result_edit(sessions, interaction):
    """Bind edits to an accepted plan; existing DAG references supply unchanged work."""
    from pathlib import Path
    from agent.schemas import AgentRequest, StepOutputRef, PriorOutputRef
    from agent.orchestration.prior_outputs import bind_output, channel_for
    from .session_state import digest
    from .dialogue_execution import _bind_arguments
    sid = sessions._interaction_session_id
    rid = interaction.submission['rerun_revision_id']
    state, revision, run = accepted_analysis(sessions, sid, rid)
    from agent.tools.analysis.cell_representation import PT_DECLARATIONS, PT_TRAIN
    if rid != interaction.base_revision_id:
        raise ParameterEditUnavailable('Continue from the selected result before running its changes.')
    rows = _serialize(interaction.submission.get('parameter_overrides', ()))
    if not rows or any(not row.get('step_id') or row.get('source') or row.get('resource_id') for row in rows):
        raise ParameterEditUnavailable('Select parameters on exact recorded steps.')
    registry = sessions._application.registry
    offered = result_parameters(sessions, sid, rid)
    for row in rows:
        step = next((s for s in offered['steps'] if s['step_id'] == row['step_id']
                     and s['tool'] == row['tool'] and s['native_function'] == row.get('native_function')), None)
        if step is None:
            raise ParameterEditUnavailable('The selected operation is not an accepted step of this analysis.')
        names = set(row['value']) if row['argument'] == 'kwargs' else {row['argument']}
        if row['tool'] == PT_TRAIN and names.intersection(PT_DECLARATIONS):
            raise ParameterEditUnavailable('Edit the supervised genes or start a guided PT request to specify holdouts.')
        if names - {p['argument'] for p in step['parameters'] if p['editable'] and p['kwarg'] == (row['argument'] == 'kwargs')}:
            raise ParameterEditUnavailable('The selected value is not an adjustable scientific parameter.')
    values = _bind_arguments(registry, '', {}, declarations(rows, registry))
    # The accepted selected value is an ordinary effective parameter. Pin it on
    # every recorded clustering step before edits, including downstream reruns.
    # Do not materialize unrelated native defaults into a second parameter system.
    stored = {s.step_id:s for s in run.steps}
    baseline = []
    for step in run.plan.steps:
        recorded = (stored[step.step_id].result or {}).get('parameters', {})
        selection = recorded.get('parameter_selection')
        args = dict(step.arguments)
        if step.tool_name == PT_TRAIN:
            # Accepted plans can contain retired preparation arguments.
            spec = registry.get(step.tool_name)
            args = {k: v for k, v in args.items() if k in spec.required_arguments or k in spec.optional_arguments}
        if selection is not None:
            parameter = selection['parameter']
            effective = recorded.get('effective_native_parameters', {})
            if parameter in effective and selection['origin'] in ('automatic','retained_fitted'):
                args['kwargs'] = {**_serialize(args.get('kwargs', {})), parameter: _serialize(effective[parameter])}
                args['parameter_origin']='retained_fitted'
        baseline.append(replace(step, arguments=args))
    baseline = replace(run.plan, steps=tuple(baseline))
    children = annotation_operations(run, sessions._application.run_store, registry)
    ordinary = [row for row in rows if row['step_id'] not in children]
    plan = bind_plan(baseline, ordinary, values, registry, {})
    for row in rows:
        if row['step_id'] not in children:
            continue
        child = children[row['step_id']]
        steps = []
        for step in plan.steps:
            if step.step_id == child['parent_step_id']:
                overrides = _serialize(step.arguments.get('operation_overrides', {}))
                change = overrides.setdefault(row['step_id'],dict(branch_id=child['branch_id'],
                    operation_id=child['operation_id'],tool_name=row['tool'],function_name=row['native_function'],arguments={}))
                if row['argument']=='kwargs':
                    change['arguments']['kwargs']={**change['arguments'].get('kwargs',{}),**row['value']}
                else:
                    change['arguments'][row['argument']]=row['value']
                step=replace(step,arguments=dict(step.arguments,operation_overrides=overrides))
            steps.append(step)
        plan=replace(plan,steps=tuple(steps))
    # An explicit selection-policy edit requests a new selection/default, rather
    # than merely changing a sibling kwarg. A simultaneous numeric edit prevails.
    revised=[]
    for step in plan.steps:
        selected=(stored[step.step_id].result or {}).get('parameters',{}).get('parameter_selection')
        args=dict(step.arguments)
        if step.tool_name == 'call_scATAC_peaks':
            from agent.tools.analysis import macs3
            edits = {row['argument'] for row in ordinary if row['step_id'] == step.step_id}
            try:
                macs3.revise_size_settings(args, edits)
            except ValueError as exc:
                raise ParameterEditUnavailable(str(exc)) from exc
        target_parameter = TARGET_PARAMETERS.get((step.tool_name.removeprefix('run_'), args.get('function_name')))
        step_edits = {row['argument']: row['value'] for row in ordinary if row['step_id'] == step.step_id}
        # A result edit to the shared native control also replaces a carried
        # scalar declaration. Fresh calls still reject conflicting declarations.
        if (step.tool_name == 'run_snapatac2' and args.get('counting_strategy') is not None
                and 'counting_strategy' in step_edits.get('kwargs', {}) and 'counting_strategy' not in step_edits):
            args['counting_strategy'] = step_edits['kwargs']['counting_strategy']
        target_options = TARGET_FIELDS.intersection(step_edits)
        if target_parameter:
            trial = step_edits.get('target_candidate_trial')
            if trial is not None:
                if set(step_edits) != {'target_candidate_trial'} or not any(
                        row['trial'] == trial for row in (selected or {}).get('nearest', ())):
                    raise ParameterEditUnavailable('Select one retained trial without changing its recorded search inputs.')
            elif step_edits:
                for key in (*CANDIDATE_SOURCE, 'target_candidate_trial'):
                    args.pop(key, None)
            if step_edits and trial is None:
                policy_edit = step_edits.get('parameter_selection')
                explicit_native = target_parameter in step_edits.get('kwargs', {})
                has_target = (selected or {}).get('strategy') == 'target_count'
                requested_target = policy_edit == 'target_count' or bool(target_options)
                if requested_target and (explicit_native or policy_edit in ('asw', 'native_defaults')):
                    raise ParameterEditUnavailable('Choose either a target-count search or explicit native settings for this edit.')
                if requested_target or has_target and policy_edit is None and not explicit_native:
                    args['parameter_selection'] = 'target_count'
                    args.pop('target_count_conflict', None)
                    args.pop('parameter_origin', None)
                    args.pop('require_asw', None)
                    args['kwargs'] = {k: v for k, v in args.get('kwargs', {}).items() if k != target_parameter}
                    if 'target_count_source' not in step_edits:
                        source_edits = {'target_cluster_count', 'target_reference_field'} & target_options
                        if len(source_edits) == 2:
                            raise ParameterEditUnavailable('Choose the target count source for this edit.')
                        if source_edits:
                            args['target_count_source'] = 'explicit' if 'target_cluster_count' in source_edits else 'reference'
                    from agent.tools.analysis.target_cluster_count import validate_policy
                    try:
                        validate_policy(step.tool_name.removeprefix('run_'), args['function_name'], args, target_parameter)
                    except ValueError as exc:
                        raise ParameterEditUnavailable(str(exc)) from exc
                    mode = args.get('target_count_source')
                    by_reference = mode == 'reference' or mode is None and args.get('target_reference_field') is not None
                    needed = 'target_reference_field' if by_reference else 'target_cluster_count'
                    if args.get(needed) is None:
                        raise ParameterEditUnavailable('Supply a target count or an exact reference label field for this edit.')
                elif has_target:
                    for key in ('target_count_conflict', *TARGET_FIELDS):
                        args.pop(key, None)
                    if explicit_native and policy_edit is None:
                        args.pop('parameter_selection', None)
        if selected is not None or target_parameter:
            parameter = selected['parameter'] if selected is not None else target_parameter
            edits=[row for row in ordinary if row['step_id']==step.step_id]
            explicit=any(row['argument']=='kwargs' and parameter in row['value'] for row in edits)
            policy=next((row['value'] for row in edits if row['argument']=='parameter_selection'),None)
            if explicit or policy is not None:args.pop('parameter_origin',None)
            if policy is not None:
                args['require_asw']=policy=='asw'
                if not explicit:
                    if policy=='native_defaults' and parameter=='num_clusters':
                        raise ParameterEditUnavailable('This native function has no num_clusters default; supply an explicit cluster count.')
                    args['kwargs']={k:v for k,v in args.get('kwargs',{}).items() if k!=parameter}
        revised.append(replace(step,arguments=args))
    plan=replace(plan,steps=tuple(revised))
    qc_edits={row['step_id'] for row in ordinary if row['argument'] in ('qc_thresholds','qc_population')
              or row['argument']=='kwargs' and set(row['value'])&{'min_counts','min_tsse','min_num_fragments','whitelist','inplace'}}
    from agent.orchestration.native_parameters import parameter_edit_descendants
    qc_affected=parameter_edit_descendants(plan.steps,qc_edits)
    qc_steps={step.step_id for step in plan.steps if step.step_id in qc_affected
              and step.tool_name=='run_snapatac2' and step.arguments.get('function_name')=='pp.filter_cells'}
    if qc_steps:
        from agent.orchestration.native_parameters import coordinate_native_parameters
        from agent.orchestration.scientific_inputs import ScientificDiagnostic
        selection_sources={step.step_id:(step.tool_name,dict(step.arguments)) for step in plan.steps}
        for step_id in qc_steps:
            _,args=selection_sources[step_id]
            source=args.get('input_path')
            if isinstance(source,StepOutputRef) and source.step_id not in qc_affected:
                producer=registry.get(stored[source.step_id].tool_name)
                ports=[port for port in producer.semantic_planning.producer_ports
                       if any(member.field_name==source.output_key for member in port.members)]
                if len(ports)==1:
                    pin=bind_output(sessions._application.run_store,registry,run.run_id,source.step_id,ports[0].name)
                    args['input_path']=PriorOutputRef(pin,source.output_key)
        try:
            coordinated=coordinate_native_parameters(selection_sources,registry,only=qc_steps,
                                                     sessions=sessions,observe_existing=True)
        except ScientificDiagnostic as exc:
            raise ParameterEditUnavailable(str(exc)) from exc
        revised=[]
        for step in plan.steps:
            effective=coordinated[step.step_id][1]
            if 'qc_selection' not in effective:
                revised.append(step)
                continue
            decision=effective['qc_selection']
            if step.step_id in qc_steps and decision['method'] is None:
                raise ParameterEditUnavailable('Supply the exact QC population history or explicitly request native defaults.')
            revised.append(replace(step,arguments=dict(step.arguments,qc_selection=decision)))
        plan=replace(plan,steps=tuple(revised))
    affected = {s.step_id for s, old in zip(plan.steps, baseline.steps) if s.arguments != old.arguments}
    if not affected:
        raise ParameterEditUnavailable('Change at least one recorded parameter before running.')
    while True:
        expanded = affected | {s.step_id for s in plan.steps if affected.intersection(s.depends_on)
            or any(isinstance(v, StepOutputRef) and v.step_id in affected for v in s.arguments.values())}
        units = {row.result.get('execution_unit') for row in run.steps if row.step_id in expanded and row.result}
        units.update(expanded)
        expanded |= {row.step_id for row in run.steps if row.result and row.result.get('execution_unit') in units - {None}}
        if expanded == affected:
            break
        affected = expanded
    request_id = 'turn-' + digest(dict(session=sid, turn=interaction.turn_id))
    # The existing application owner allocates this run's output location.
    effective_request, _ = sessions._application._prepare_request(AgentRequest(request_id, run.request.prompt, {}))
    old_root, new_root = Path(run.request.inputs['output_dir']), Path(effective_request.inputs['output_dir'])
    stored = {s.step_id:s for s in run.steps}
    from agent.tools.analysis import dna_variants, go_enrichment, gwas_enrichment, motif_enrichment, tf_target_enrichment, variant_prioritization
    figure_edits = {owner.TOOL: owner for owner in (go_enrichment, gwas_enrichment, motif_enrichment, dna_variants, tf_target_enrichment, *variant_prioritization.OWNERS.values())}
    planned = {s.step_id:s for s in plan.steps}
    steps = []
    for step in plan.steps:
        if step.step_id not in affected:
            continue
        args = dict(step.arguments)
        if (owner := figure_edits.get(step.tool_name)) is not None:
            edits = {row['argument'] for row in ordinary if row['step_id'] == step.step_id}
            parents = set(step.depends_on) | {v.step_id for v in args.values() if isinstance(v, StepOutputRef)}
            if edits and edits <= owner.PLOT_PARAMETERS and not parents.intersection(affected):
                port = next(p.name for p in registry.get(step.tool_name).semantic_planning.producer_ports
                            if any(m.field_name == 'manifest_path' for m in p.members))
                prior = bind_output(sessions._application.run_store, registry, run.run_id, step.step_id, port)
                args.update(plot_source_path=PriorOutputRef(prior, 'manifest_path'),
                            plot_source_sha256=PriorOutputRef(prior, 'manifest_sha256'))
            else:
                for key in owner.PLOT_SOURCE:
                    args.pop(key, None)
        if args.get('target_candidate_trial') is not None and not any(
                row['step_id'] == step.step_id and row['argument'] == 'target_candidate_trial' for row in ordinary):
            for key in (*CANDIDATE_SOURCE, 'target_candidate_trial'):
                args.pop(key, None)
        if 'target_candidate_trial' in args:
            edits = [row for row in ordinary if row['step_id'] == step.step_id]
            parents = set(step.depends_on) | {value.step_id for value in args.values() if isinstance(value, StepOutputRef)}
            if len(edits) != 1 or parents.intersection(affected):
                raise ParameterEditUnavailable('Accept the retained trial with its existing graph and upstream results.')
            prior = bind_output(sessions._application.run_store, registry, run.run_id, step.step_id, 'matrix')
            args.update(target_candidate_path=PriorOutputRef(prior, 'manifest_path'),
                        target_candidate_sha256=PriorOutputRef(prior, 'manifest_sha256'))
        if step.tool_name == 'annotate_scATAC_cell_types' and stored[step.step_id].result is not None:
            prior = bind_output(sessions._application.run_store,registry,run.run_id,step.step_id,'annotation')
            args['previous_annotation_path']=PriorOutputRef(prior,'manifest_path')
            if any(r['step_id'] == step.step_id and r['argument'] in ('species', 'tissue') for r in ordinary):
                from agent.tools.analysis import unified_annotation as marker
                from agent.tools.analysis.sequence_prediction import library
                lib = library()
                entry = marker.installed(lib, args['marker_reference_id'], use_default=False)
                species, tissues = marker.options(lib.check(entry))
                scoped = dict(species=marker.species_scope(args.get('species'), species),
                              tissue=marker.canonical(args.get('tissue'), {**tissues, marker.ALL: "I'm not sure"}))
                if not all(scoped.values()):
                    raise ParameterEditUnavailable('Select canonical species and tissue values from the managed marker reference.')
                args.update(scoped)
        semantic = registry.get(step.tool_name).semantic_planning
        for name, value in args.items():
            if isinstance(value, StepOutputRef) and value.step_id not in affected:
                producer = registry.get(planned[value.step_id].tool_name).semantic_planning
                consumers = [p for p in semantic.consumer_ports if any(m.field_name == name for m in p.members)]
                ports = [p for p in producer.producer_ports if any(m.field_name == value.output_key for m in p.members)]
                compatible = []
                for port in ports:
                    try:
                        binding = bind_output(sessions._application.run_store, registry, run.run_id, value.step_id, port.name)
                        if len(consumers) != 1:
                            continue
                        channel_for(binding, step.tool_name, consumers[0].name, registry)
                        compatible.append(binding)
                    except (ValueError, RuntimeError):
                        continue
                if len(compatible) != 1:
                    raise ParameterEditUnavailable('This recorded dependency has no unambiguous supported accepted-output binding.')
                args[name] = PriorOutputRef(compatible[0], value.output_key)
            elif name == 'output_dir' and isinstance(value, str):
                try:
                    args[name] = str(new_root / Path(value).relative_to(old_root))
                except ValueError as exc:
                    raise ParameterEditUnavailable('This analysis used an output location outside its managed run. It cannot be reused for an edit.') from exc
        source = (stored[step.step_id].result or {}).get('source_identity', {})
        if (isinstance(source, dict) or hasattr(source, 'get')) and source.get('sha256') and 'input_sha256' in registry.get(step.tool_name).optional_arguments:
            if not isinstance(args.get('input_path'), (StepOutputRef, PriorOutputRef)):
                args['input_sha256'] = source['sha256']
        if step.tool_name == PT_TRAIN:
            from .pt_preparation import prepare_edit
            edits = {row['argument'] for row in ordinary if row['step_id'] == step.step_id}
            args = prepare_edit(sessions, interaction, state, stored[step.step_id], args, edits)
        steps.append(replace(step, arguments=args, depends_on=tuple(d for d in step.depends_on if d in affected)))
    plan = replace(plan, plan_id=request_id + ':accepted-edit', request_id=request_id, steps=tuple(steps))
    outputs = [dict(name=o.name, step_id=o.step_id, output_key=o.output_key)
               for o in revision.outputs if o.run_id == run.run_id and o.step_id in affected]
    from agent.orchestration.clustering_dependencies import deferred_source
    origin = sessions.load(sid).turn(revision.turn_id)
    outputs.extend(dict(name=selection.name, step_id=selection.step_id, output_key=selection.output_key)
                   for selection in origin.selections
                   if selection.step_id in affected and deferred_source(stored[selection.step_id]))
    retained = [dict(name=o.name, run_id=o.run_id, step_id=o.step_id, output_key=o.output_key,
                     accepted_step_sha256=o.accepted_step_sha256) for o in revision.outputs
                if not (o.run_id == run.run_id and o.step_id in affected)]
    if not outputs:
        raise ParameterEditUnavailable('The edited steps do not supply a selected output of this result.')
    return dict(kind='execute', operation='plan', tool=steps[0].tool_name, request_id=request_id,
        revision_id=rid, result_edit=dict(revision_id=rid, run_id=run.run_id, run_result_sha256=revision.run_result_sha256),
        inputs=values, arguments=rows, native_plan=plan.to_dict(), outputs=outputs, retained_outputs=retained,
        objective=run.request.prompt)


def validate_result_edit(interaction):
    """Replay the structured capture; accepted RunStore checks remain at execution."""
    record = interaction.admitted
    validate_capture(interaction)
    if (record['result_edit']['revision_id'] != interaction.base_revision_id
            or record['revision_id'] != interaction.submission.get('rerun_revision_id')
            or record['result_edit']['revision_id'] != record['revision_id']):
        raise ValueError('Parameter edits differ from their captured result.')
