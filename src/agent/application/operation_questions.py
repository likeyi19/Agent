"""Present missing arguments for one operation and apply addressed form answers."""
from agent.schemas import PriorOutputRef, StepOutputRef
from agent.schemas.orchestration import _serialize
from agent.orchestration.registry import PlanningSourceEligibility
from agent.orchestration.preparation_dependencies import requirement_sources
from agent.orchestration.semantic_compiler import ScientificRequirement
from agent.orchestration.scientific_inputs import ScientificDiagnostic
from . import preparation_state as records, scientific_task as tasks
from .session_state import SessionConflictError, digest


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
                        applicable_fields=(), excluded=(), observed_fields=None, view=None):
    """Project real captured fields for one exact consumer's dataset port.

    This projection
    adds question/consumer identities, without choosing a scientific grouping.
    """
    spec = tool.required_arguments.get(argument, tool.optional_arguments.get(argument))
    if spec is None or spec.planning is None or spec.planning.observation_source is None:
        return []
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == spec.planning.observation_source)
    observed, overwritten = _field_object(tool, port, arguments, selected, registry, store,
                                           retained_obs=spec.planning.observation_axis == 'obs')
    if observed is None:
        return []
    axis = spec.planning.observation_axis
    sources = []
    if view and not observed.filters and not overwritten:
        ref = view.source_reference(arguments.get(port.members[0].field_name), selected, port=port)
        if ref and 'resource_id' in ref:
            identity = dict(tool=tool.name, port=port.name, argument=argument, axis=axis,
                            resource_id=ref['resource_id'], source_sha256=observed.sha256)
            row = (observed_fields or {}).get(ref['resource_id'], {})
            fields = (row if axis == 'obs' else row.get('axes', {}).get(axis, {})).get('fields', ())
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


def questions_for(operation, op, missing, owner_requirements, *, sessions, current, state,
                  context, view, calls):
    """Render this function's missing operands with choices from the actual objects."""
    app = sessions._application
    observed_fields = sessions._observed_fields
    request_id = view.admitted['request_id']
    requirements = [r.to_dict() for r in missing]
    tool = app.registry.get(operation.tool_name)
    if tool.confirm_parameters and not op.get('origin'):
        unresolved = {r['argument'] for r in (*requirements, *owner_requirements)}
        fields = tool.confirm_parameters(tool, operation.arguments, unresolved)
        for name, details in fields.items():
            requirements = [r for r in requirements if r['argument'] != name]
            if details is None or name in op.get('defaults', {}) or name in op.get('settings', {}):
                continue
            req = ScientificRequirement(request_id, operation.step_id, tool.name, None, name, name, 'scalar')
            owner_requirements.append(dict(req.to_dict(), applicability=details))
    requirements = [r for r in requirements if not (r['kind'] == 'application' and owner_requirements)]
    owner_keys = {(r['step_id'],r['argument'],r.get('member')) for r in owner_requirements}
    requirements = [r for r in requirements if (r['step_id'],r['argument'],r.get('member')) not in owner_keys]
    # When an owner observes actual choices for a source, resolve its
    # prerequisites before generic requested-parameter forms for that step.
    observed_keys = ('observed_selection', 'multiple_selection', 'selection_mapping',
                     'selection_builder', 'indexed_selection')
    observed = [r for r in owner_requirements if any(r['applicability'].get(k) for k in observed_keys)
                or r['kind'] == 'scalar' and r['argument'] in ('method', 'species', 'assembly')]
    requirements = observed + requirements + [r for r in owner_requirements if r not in observed]
    selected = {c.step_id:(c.tool_name, c.arguments) for c in calls}
    category_options = {}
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
                    row = observed_fields.get((ref or {}).get('resource_id'), {})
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
                requirements.append(ScientificRequirement(request_id, req['step_id'],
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
                    raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                        'The selected field has no compatible observed categories. Choose a different field.')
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
        if req['kind'] == 'external_input' or (
                req['kind'] == 'resource' and req['port'] in tool.source_input_types
                and not req.get('applicability', {}).get('observed_selection')):
            port = tool.input_ports[req['port']]
            if port.name in tool.source_input_types:
                req['applicability'] = dict(req.get('applicability', {}),
                    source_input_types=tool.source_input_types[port.name])
            offers = tuple(req.get('offers', ()))
            if req['kind'] == 'external_input':
                component = tool.reference_component(port.name)
                offers += tuple(dict(handle=identity, label=row['label'], port=port.name,
                                     component=row['components'][component], reference_component=True)
                                for identity, row in sessions._resources.items()
                                if row and component in row['components'])
            offers += view.choices(tool, port, operation.arguments)
            if (not offers and plan and plan.source_eligibility == PlanningSourceEligibility.UPSTREAM_RESULT_ONLY
                    and not req.get('waiting_on') and req['port'] not in tool.source_input_types):
                raise ScientificDiagnostic('ACCEPTED_SOURCE_REQUIRED', 'No compatible accepted source is available.')
            if offers and (scopes := req.get('applicability', {}).get('association_source_scopes')):
                from agent.tools.analysis.gwas_inputs import association_source_offers
                offers = association_source_offers(offers, operation.arguments, scopes)
            if offers:
                addressed = ScientificRequirement(request_id, req['step_id'], req['tool_name'],
                    req['native_function'],req['port'],req['argument'],'resource',
                    dependencies=tuple(req.get('dependencies', ())))
                requirements[index] = dict(req, **addressed.to_dict(), offers=offers)
            continue
        if req.get('applicability', {}).get('observed_selection'):
            continue
        # Attach exact source identities without expanding the owner's choices.
        offers = source_field_offers(app.registry, current, state.interactions, tool,
            req['argument'], operation.arguments, selected, store=app.run_store,
            observed_fields=observed_fields, view=view,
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
            field_req = ScientificRequirement(request_id, req['step_id'], req['tool_name'],
                req['native_function'], req['port'], req['argument'], 'resource',
                member=req.get('member'), dependencies=tuple(req.get('dependencies', ())))
            requirements[index] = dict(req, **field_req.to_dict(), offers=offers)
    if not requirements:
        return [], []
    scope = requirement_sources([operation.step_id], calls, app.registry)[operation.step_id]
    visible = [dict(req, **scope) for req in requirements
               if not pending.intersection(req.pop('waiting_on', ()))
               and (req['step_id'], req['argument']) not in unresolved_observations]
    return visible, [{k: r[k] for k in ('argument', 'member', 'port', 'kind') if r.get(k) is not None}
                     for r in requirements]


def apply_reference(task, previous, setting, turn_id):
    requirement = records.current_requirement(records.observation(previous))
    if (not requirement or not requirement.get('applicability', {}).get('reference_upload')
            or previous.turn_id != task['turn_id']
            or any(setting.get(key) != requirement.get(field) for key, field in (
                ('tool', 'tool_name'), ('step_id', 'step_id'), ('argument', 'argument'),
                ('native_function', 'native_function')))):
        raise SessionConflictError('The selected reference does not answer this question.')
    op = tasks.pending(task).get(setting['step_id'])
    if not op or op['tool_name'] != setting['tool']:
        raise SessionConflictError('The selected operation changed.')
    tasks.set_value(op, setting['argument'], setting['value'], turn_id)


def typed_answer(sessions, interaction, state, task, *, choice=None):
    """Apply authenticated form fields to their addressed operation."""
    selection = (dict(question_turn_id=task['turn_id'], handle=choice) if choice else
                 (interaction.submission or {}).get('clarification_choice') or {})
    if 'handles' not in selection and (not selection.get('handle', '').startswith('spp.') or selection['handle'].endswith('.correct')):
        return None
    preceding = tuple(i for i in state.interactions if i.turn_id != interaction.turn_id)
    previous = next((i for i in preceding if i.turn_id == selection.get('question_turn_id')), None)
    if previous is None:
        raise SessionConflictError('Unknown preparation question.')

    if not task or task['turn_id'] != previous.turn_id or not records.resumable(state,previous):
        raise SessionConflictError('The selected scientific question is stale.')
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
            value = (req['choices'][index] if req['kind'] == 'scalar' else _serialize(req['offers'][index]))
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

    ops = tasks.pending(task)
    evidence = []
    selected_values = []
    for req in records.observation(previous)['requirements']:
        key = req['requirement_id']
        if key not in values:
            continue
        value = values[key]
        records.validate_choice(req,selected[key],value)
        answer = dict(step_id=req['step_id'], argument=req['argument'], member=req.get('member'),
            kind=req['kind'], value=_serialize(value), provenance='interpreted_choice' if choice else 'exact_submission', requirement_id=key,
            question_turn_id=previous.turn_id)
        evidence.append(answer)
        selected_values.append((answer, req))
    supplied = {(a['step_id'], a['argument']): a['value'] for a, _ in selected_values}
    for answer, req in selected_values:
        step, name, value = req['step_id'], req['argument'], answer['value']
        op = ops[step]
        details = req.get('applicability', {})
        if 'previous_value' in details:
            tool = sessions._application.registry.get(op['tool_name'])
            current = {arg: v for (key, arg), v in supplied.items() if key == step}
            if tool.confirmed_default and tool.confirmed_default(name, value, current, details):
                op['sources'] = [s for s in op['sources'] if not (
                    s['kind'] == 'SemanticReview' and s['target_port'] == req['port'])]
                op.setdefault('defaults', {})[name] = dict(value=value, turn_id=interaction.turn_id)
                continue
        if details.get('coordinate_conflict'):
            op.setdefault('coordinate_answers', []).append(name)
        if details.get('category_source'):
            op.setdefault('categories', {})[name] = _serialize(details['category_source'])
        if req['kind']=='resource':
            if value.get('reference_component'):
                tasks.set_source(op, req['port'], [dict(kind='SemanticRequestInputSource',
                    target_port=req['port'], input_name=value['handle'], registration=value['component']['sha256'])])
                continue
            if value.get('source_input') or 'accepted_binding' in value:
                field, kind = ('input_name','SemanticRequestInputSource') if value.get('source_input') else ('handle','SemanticContextSource')
                tasks.set_source(op, req['port'], [dict(kind=kind,target_port=req['port'], **{field:value['handle']})])
                if value.get('source_input'):
                    op['sources'][-1]['registration'] = value['component']['member']['record_sha256']
                continue
            op.setdefault('resources', {})[name] = value
            if value.get('argument') != name or 'value' not in value:
                continue
            value = value['value']
        # Resource offers carry the complete selection map, including previous members.
        member = None if req['kind'] == 'resource' else req.get('member')
        tasks.set_value(op, name, value, interaction.turn_id, member=member, port=req['port'])
    return evidence
