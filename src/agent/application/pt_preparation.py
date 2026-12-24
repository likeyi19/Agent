"""Resolve the scientific role of a proposed exclusion on a PT reference."""

from dataclasses import replace

from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement
from agent.schemas import StepOutputRef
from agent.schemas.verification_authority import digest
from agent.tools.analysis.cell_representation import PT_TRAIN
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


def reference_choice(arguments, selected, answered, registry):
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
    identity = digest([source, parent['input_path'], observed.sha256, condition, filters])
    if answered:
        answer, requirement = answered
        proposal = requirement['applicability']
        if proposal.get('exclusion_sha256') != identity or answer not in requirement['offers']:
            raise ScientificDiagnostic('PREPARATION_CONTEXT_CHANGED', 'The proposed PT reference changed.')
        if answer['handle'] == 'pt.remove':
            return
        independent = [f for i, f in enumerate(filters) if i not in proposal['excluded_predicates']]
        if not independent:
            arguments['input_path'] = parent['input_path']
        return source.step_id, independent, proposal['pt_exclusion']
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
    excluded = [i for i, f in enumerate(filters) if f not in independent]
    options = tuple(dict(handle=key, label=label) for key, label in (
        ('pt.hold', 'Keep graph targets and withhold supervision'),
        ('pt.remove', 'Remove cells before constructing the graph')))
    raise ScientificInputRequired(ScientificInputRequirement('held_out_genes', 'held_out_genes',
        offers=options, applicability=dict(observed_selection=True, pt_exclusion=names,
            exclusion_sha256=identity, excluded_predicates=excluded)), bindings=arguments)


def independently_needed(producer, operations, changes, products):
    """Only the training edges being redirected stop consuming this population."""
    return producer in products or any(producer in op.dependencies and op.step_id not in changes
                                       for op in operations)


def apply_choice(analysis, changes, products):
    """Change the training reference without changing a separately requested population."""
    if not changes:
        return analysis
    steps = {op.step_id: op for op in analysis.operations}
    for consumer, (producer, remaining) in changes.items():
        parent, fit = steps[producer], steps[consumer]
        keep = independently_needed(producer, steps.values(), {consumer}, products)
        if remaining:
            if not keep:
                steps[producer] = replace(parent, arguments=dict(parent.arguments, filters=remaining))
            else:
                # The requested subset and the training population have different cells.
                key = consumer + '.reference'
                while key in steps:
                    key += '_'
                arguments = {k: v for k, v in parent.arguments.items() if k not in ('criteria', 'selections')}
                steps[key] = replace(parent, step_id=key, arguments=dict(arguments, filters=remaining))
                source = replace(fit.arguments['input_path'], step_id=key)
                steps[consumer] = replace(fit, arguments=dict(fit.arguments, input_path=source),
                    dependencies=tuple(key if d == producer else d for d in fit.dependencies))
        else:
            steps[consumer] = replace(fit, arguments=dict(fit.arguments, input_path=parent.arguments['input_path']),
                dependencies=tuple(dict.fromkeys(d for d in (*fit.dependencies, *parent.dependencies) if d != producer)))
            if not keep:
                del steps[producer]
    return replace(analysis, operations=tuple(steps.values()))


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
            if args.get('training_genes') is not None and edits <= {'steps', 'log_steps', 'save_steps'}:
                if args.get('resume_checkpoint'):
                    from agent.tools.models.training_checkpoint import prepare_parent
                    return prepare_parent(PT_TRAIN, args, ctx)
                return args
            if 'training_genes' not in args and not args.get('resume_checkpoint'):
                args['supervision'] = 'all'
            prepared = spec.preparation_owner(args, ctx)
    except ScientificDiagnostic as exc:
        raise ParameterEditUnavailable(str(exc)) from exc
    except ScientificInputRequired as exc:
        raise ParameterEditUnavailable('Use a guided PT request to resolve the required inputs or checkpoint.') from exc
    return prepared
