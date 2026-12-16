"""Resolve the scientific role of a proposed exclusion on a PT reference."""

from dataclasses import replace

from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement
from agent.schemas import StepOutputRef
from agent.schemas.verification_authority import digest
from agent.tools.analysis.cell_representation import PT_DECLARATIONS, PT_TRAIN
from agent.tools.analysis.cell_subsetting import TOOL, combine_filters


def unrequested_subset(operations, explicit, admitted):
    """A bare proposal supplies no authority to filter a declared PT reference."""
    by_id = {op.step_id: op for op in operations}
    if admitted.get('tool') == TOOL:
        return {}
    requested = [r for r in admitted.get('requested_parameters', ()) if not isinstance(r, str)]
    changes = {}
    for op in operations:
        source = op.arguments.get('input_path')
        if op.tool_name != PT_TRAIN or not op.arguments.get('held_out_genes') or not isinstance(source, StepOutputRef):
            continue
        parent = by_id[source.step_id]
        if parent.tool_name != TOOL or parent.arguments.keys() & {'criteria', 'selections', 'filters'}:
            continue
        if parent.arguments.get('input_path') is not None and not any(
                r['tool'] == TOOL and r.get('step_id') in (None, parent.step_id) for r in (*explicit, *requested)):
            changes[op.step_id] = (parent.step_id, ())
    return changes


def reference_choice(arguments, selected, answer, registry):
    """Compare actual columns before asking about category restrictions on the PT field."""
    from .observation_preparation import equivalent_field
    from .source_observations import existing_object, observation_frame
    from agent.tools.analysis.cell_subsetting import positions

    source = arguments.get('input_path')
    if not isinstance(source, StepOutputRef):
        return
    producer, parent = selected[source.step_id]
    if producer != TOOL or not parent.get('filters'):
        return
    filters = combine_filters(parent['filters'])
    fields = {f['field'] for f in filters if f['mode'] in ('in', 'out')}
    if not fields:
        return
    condition = arguments.get('condition_column')
    if not condition:
        raise ScientificInputRequired(ScientificInputRequirement('condition_column', 'condition_column', 'scalar'),
                                      bindings=arguments)
    observed = existing_object(parent.get('input_path'), selected, registry)
    if not observed or observed.sha256 != parent.get('input_sha256'):
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Produce and select the filter input first.')
    frame = observation_frame(observed, (condition, *(f['field'] for f in filters)))
    same = {field for field in fields if equivalent_field((condition, field), frame.__getitem__)}
    if not same:
        return
    # Compute the difference caused only by condition membership. Never infer
    # holdouts from categories that disappear during independent QC.
    independent = [f for f in filters if f['mode'] not in ('in', 'out') or f['field'] not in same]
    labels = frame[condition]
    lost = set(labels.iloc[positions(frame, independent)].dropna()) - set(labels.iloc[positions(frame, filters)].dropna())
    if not lost:
        return
    if not all(isinstance(v, str) for v in lost):
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Select the measured perturbation field.')
    names = sorted(lost)
    identity = digest([source, parent['input_path'], observed.sha256, condition, filters])
    options = tuple(dict(handle=key, label=label, exclusion_sha256=identity) for key, label in (
        ('pt.hold', 'Keep graph targets and withhold supervision'),
        ('pt.remove', 'Remove cells before constructing the graph')))
    if not answer:
        raise ScientificInputRequired(ScientificInputRequirement('held_out_genes', 'held_out_genes',
            offers=options, applicability=dict(observed_selection=True, pt_exclusion=names)), bindings=arguments)
    if answer not in options:
        raise ScientificDiagnostic('PREPARATION_CONTEXT_CHANGED', 'The proposed PT reference changed.')
    if answer['handle'] == 'pt.remove':
        return
    if independent:
        parent['filters'] = independent
    else:
        arguments['input_path'] = parent['input_path']
    return source.step_id, independent, names


def apply_choice(analysis, changes):
    """Apply only the confirmed change to an exclusive predicate producer."""
    for consumer, (producer, remaining) in changes.items():
        step = next(op for op in analysis.operations if op.step_id == producer)
        if any(producer in op.dependencies and op.step_id != consumer for op in analysis.operations):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                'Apply the shared population filters separately, then select the intended PT reference.')
        if remaining:
            analysis = replace(analysis, operations=tuple(
                replace(op, arguments=dict(op.arguments, filters=remaining)) if op.step_id == producer else op
                for op in analysis.operations))
        else:
            analysis = replace(analysis, operations=tuple(
                replace(op, arguments=dict(op.arguments, input_path=step.arguments['input_path']),
                        dependencies=tuple(dict.fromkeys(
                            d for d in (*op.dependencies, *step.dependencies) if d != producer)))
                if op.step_id == consumer else op for op in analysis.operations if op.step_id != producer))
    return analysis


def split_binding(arguments):
    return digest({k: arguments.get(k) for k in (
        'input_path', 'condition_column', 'control_label', 'training_genes', 'pt_panel_sha256', 'resume_checkpoint')})


def receipt(op, initial, prior):
    return dict(step_id=op.step_id, pt_split=split_binding(op.arguments),
                declarations={k: digest(v) for k, v in initial.items() if k in PT_DECLARATIONS},
                replaces_filter=prior.step_id if prior else None,
                superseded={k: digest(v) for k, v in (prior.arguments if prior else {}).items()
                            if k in ('criteria', 'selections')})


def check_declarations(plan, rows, admitted):
    """Match preparation-only requests to their exact resolved positive-list consumer."""
    from .turn_decisions import IntentError
    bindings = [r for r in admitted.get('native_resource_bindings', ()) if 'pt_split' in r]
    for binding in bindings:
        step = next((s for s in plan.steps if s.step_id == binding['step_id'] and s.tool_name == PT_TRAIN), None)
        if not step or split_binding(step.arguments) != binding['pt_split']:
            raise IntentError('planning_failed')
    remaining = []
    for row in rows:
        if row['tool'] == PT_TRAIN and row['argument'] in PT_DECLARATIONS:
            matches = [b for b in bindings if row.get('step_id') in (None, b['step_id'])
                       and b['declarations'].get(row['argument']) == digest(row['value'])]
            if len(matches) != 1:
                raise IntentError('planning_failed')
        elif row['tool'] == TOOL and any(
                row.get('step_id') in (None, b['replaces_filter'])
                and b['superseded'].get(row['argument']) == digest(row['value']) for b in bindings):
            continue
        else:
            remaining.append(row)
    return tuple(remaining)


def reference_binding(admitted, operations, changes, registry):
    """Move a registered dataset role only for a bypassed, direct source."""
    from .local_resources import LocalResourceAdmission, group_role_inputs
    metadata = admitted.get('registered_input') or {}
    if not changes or not metadata.get('roles'):
        return
    paths = {op.arguments['input_path'] for op in operations
             if op.step_id in changes and not changes[op.step_id][1]
             and isinstance(op.arguments.get('input_path'), str)}
    if not paths:
        return
    binding = LocalResourceAdmission._submission_binding(
        dict(registered_input=metadata, execution_inputs=admitted['inputs']))
    roles = list(binding.roles)
    for role in binding.roles:
        if role['tool'] != TOOL or role['port'] != 'dataset':
            continue
        path = binding.members[int(role['source'].split('.')[1])]['source_path']
        if path not in paths:
            continue
        if not any(op.tool_name == TOOL and op.arguments.get('input_path') == path for op in operations):
            roles.remove(role)
        target = dict(role, tool=PT_TRAIN)
        if target not in roles:
            roles.append(target)
    if tuple(roles) != binding.roles:
        inputs = group_role_inputs(binding, roles, registry)
        return dict(pt_reference_roles=replace(binding, roles=roles).roles, execution_inputs=inputs)


def prepare_edit(sessions, interaction, state, stored, args, edits):
    """Prepare edits on the original measured reference after accepted dependencies bind."""
    from agent.orchestration.prior_outputs import prior_output_store, session_runs
    from agent.orchestration.scientific_inputs import OperationPreparationContext
    from agent.tools.analysis.cell_representation import OWNERS
    from .shared_resources import scientific_resource_scope
    from .structured_parameters import ParameterEditUnavailable

    app = sessions._application
    spec = app.registry.get(PT_TRAIN)
    owner = getattr(sessions, '_reference_resources', None)
    ctx = OperationPreparationContext(spec, stored.step_id, app.registry, {}, {}, {}, [], sessions, interaction, {})
    if isinstance(args['input_path'], StepOutputRef):
        raise ParameterEditUnavailable('Produce the changed reference first, then select it in a guided PT request.')
    try:
        with (scientific_resource_scope(None if owner is None else owner.library),
              prior_output_store(app.run_store), session_runs(t.run_id for t in state.turns if t.run_id)):
            saved, _ = OWNERS[PT_TRAIN].load(stored.result['manifest_path'], stored.result['manifest_sha256'])
            if ctx.existing(args['input_path']).sha256 != saved['training']['source_sha256']:
                raise ParameterEditUnavailable('The original PT reference changed.')
            if edits.intersection({'condition_column', 'control_label', 'training_genes'}):
                args.pop('pt_panel_sha256', None)
            if 'training_genes' not in args and not args.get('resume_checkpoint'):
                args['supervision'] = 'all'
            prepared = spec.preparation_owner(args, ctx)
    except ScientificDiagnostic as exc:
        raise ParameterEditUnavailable(str(exc)) from exc
    except ScientificInputRequired as exc:
        raise ParameterEditUnavailable('Use a guided PT request to resolve the required inputs or checkpoint.') from exc
    return prepared
