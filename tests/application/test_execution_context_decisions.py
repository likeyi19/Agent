"""The generic execution scope is typed and conditional on captured offers."""
import json

import pytest

from agent.application.turn_decisions import Execute, IntentError, decision_schema, interpret, parse_decision


def public_context(*, offered=False):
    public = dict(bases={}, relations=['current'], dialogue=dict(outputs=[], tools=['cluster_cells']))
    if offered:
        public['dialogue']['planning_context'] = [dict(handle='ctx.0', semantic_type='cell_neighbors.v1',
            producer_tool='build_cell_neighbors', source_port='neighbors')]
    return public


def wire(value):
    return json.dumps(dict(turn_schema_version=1, decision=value))


@pytest.mark.parametrize('context', ['none', 'current'])
def test_execution_scope_is_a_closed_generic_choice(context):
    result = parse_decision(wire(dict(kind='execute_plan', target='cluster_cells', context=context)))
    assert result == Execute('cluster_cells', context=context)


@pytest.mark.parametrize('context', [None, True, 1, {}, [], '', 'parent', 'ctx.0'])
def test_context_is_never_a_locator_or_free_form_memory(context):
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='execute_plan', target='cluster_cells', context=context)))


@pytest.mark.parametrize('decision', [
    dict(kind='execute_plan', target='cluster_cells'),
])
def test_previous_execution_wires_do_not_implicitly_inherit_context(decision):
    assert parse_decision(wire(decision)).context == 'none'


@pytest.mark.parametrize('offered', [False, True])
def test_interpreter_receives_bounded_scope_instructions_without_session_identities(offered):
    class Model:
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            context_rules = [text for text in value['instructions'] if 'choose context=current only' in text]
            assert len(context_rules) == int(offered)
            assert value.get('dialogue', {}).get('planning_context') == (
                public_context(offered=True)['dialogue']['planning_context'] if offered else None)
            return wire(dict(kind='execute_plan', target='cluster_cells', context='current' if offered else 'none'))
    assert interpret(Model(), 'Continue the captured analysis.', public_context(offered=offered)).context == (
        'current' if offered else 'none')




@pytest.mark.parametrize('field,value', [
    ('delivery', 'explanation'), ('unfulfilled', 'Infer cell lineages'), ('references', 'g0'),
])
def test_research_intention_uniqueness_remains_owned_by_typed_validation(field, value):
    with pytest.raises(ValueError, match='Invalid bounded research intention'):
        Execute('cluster_cells', **{field: (value, value)})
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='execute_plan', target='cluster_cells', **{field: [value, value]})))


@pytest.mark.parametrize('change', [dict(references=['g9']), dict(retain_parameters=[dict(result='g9', argument='random_seed')])])
def test_unoffered_read_references_cannot_bind_a_task(change):
    from types import SimpleNamespace
    from agent.application.dialogue_execution import _research_intent
    decision = parse_decision(wire(dict(kind='execute_plan', target='compute_cell_umap', **change)))
    with pytest.raises(IntentError):
        _research_intent(SimpleNamespace(snapshot=dict(dialogue=dict(results=[]))), decision)


@pytest.mark.parametrize('selected', [[], ['g1']])
def test_retaining_an_offered_historical_field_does_not_select_its_dataset(selected):
    from types import SimpleNamespace
    from agent.application.dialogue_execution import _research_intent

    observation = dict(argument='groupby', field='cohort', role=None,
                       run_id='older-run', step_id='summary', tool='summarize_cell_observations')
    group = dict(handle='g1', relations=['parent'], observation_choices=[observation])
    interaction = SimpleNamespace(utterance='Use the established grouping.',
                                  snapshot=dict(dialogue=dict(results=[group])))
    decision = parse_decision(wire(dict(kind='execute_plan', target='run_chromvar', context='current',
        input_results=selected, retain_parameters=[dict(result='g1', argument='groupby',
            consumer_tool='run_chromvar', consumer_argument='group_key')])))

    intent = _research_intent(interaction, decision)
    assert intent.get('input_results', []) == selected
    assert intent['retained_parameters'] == [dict(result='g1', argument='groupby', tool='run_chromvar',
                                                  observation_argument='group_key', observation=observation)]
    for choices in ([], [observation, dict(observation, field='condition')]):
        group['observation_choices'] = choices
        with pytest.raises(IntentError, match='unavailable_context'):
            _research_intent(interaction, decision)


def test_exact_offered_field_can_bind_a_reference_operand_without_a_prior_role():
    from types import SimpleNamespace

    from agent.application.dialogue_execution import _research_intent, _with_retained
    from agent.orchestration import build_default_tool_registry

    anchor = dict(revision_id='revision', output_name='dataset', accepted_step_sha256='a' * 64)
    group = dict(handle='g0', canonical_output='r0', cell_capabilities={'obs_fields': ['observed_label']})
    interaction = SimpleNamespace(utterance='Match the observed labels.',
        snapshot=dict(dialogue=dict(results=[group], outputs=[dict(handle='r0', **anchor)])))
    decision = parse_decision(wire(dict(kind='execute_plan', target='run_scanpy', context='current',
        input_results=['g0'], retain_parameters=[dict(result='g0', argument='obs.observed_label',
            consumer_tool='run_scanpy', consumer_argument='target_reference_field')])))
    rows = _research_intent(interaction, decision)['retained_parameters']
    registry = build_default_tool_registry()
    assert rows[0]['observation'] == dict(field='observed_label', role=None, **anchor)
    assert _with_retained(registry, {}, rows) == {}  # Exact source binds later in Preparation.
    conflicting = dict(rows[0], observation=dict(rows[0]['observation'], role='query'))
    with pytest.raises(IntentError, match='invalid_reference'):
        _with_retained(registry, {}, [conflicting])


def test_prerequisite_task_rebinds_group_handles_by_exact_captured_source():
    from types import SimpleNamespace
    from agent.application.dialogue_execution import planning_task
    from agent.application.session_state import OutputLocator
    a = OutputLocator('old', 'run-a', 'step-a', 'analysis_path', 'a'*64)
    b = OutputLocator('other', 'run-b', 'step-b', 'analysis_path', 'b'*64)
    revisions = (SimpleNamespace(revision_id='old-revision', outputs=(a,)),
                 SimpleNamespace(revision_id='other-revision', outputs=(b,)))
    old = dict(handle='r0', revision_id='old-revision', output_name='old',
               accepted_step_sha256='a'*64, tool='compute_cell_umap')
    other = dict(handle='r0', revision_id='other-revision', output_name='other',
                 accepted_step_sha256='b'*64, tool='build_cell_neighbors')
    origin = SimpleNamespace(turn_id='original', preparation=None, admitted=dict(delivery=['comparison'], references=['g0']),
        snapshot=dict(dialogue=dict(outputs=[old])))
    child = SimpleNamespace(turn_id='answer', preparation=None, admitted=dict(parameter_continuation=dict(origin_turn_id='original')),
        snapshot=dict(dialogue=dict(outputs=[other, dict(old, handle='r1')])))
    state = SimpleNamespace(revisions=revisions, interactions=(origin, child))
    assert planning_task(child, state) == dict(delivery=['comparison'], references=['g1'])


def test_separable_unfulfilled_requirement_is_bound_planned_and_disclosed_without_science():
    from dataclasses import replace
    from types import SimpleNamespace
    from agent.application.dialogue_execution import admit, planning_task, completion_outcome
    from agent.orchestration import AgentRuntime, LLMPlanner, ToolRegistry, build_default_tool_registry
    from agent.orchestration.active_context import ActivePlanningContext, planning_context
    from agent.schemas import AgentRequest, RunMode, RunStatus
    omitted = 'reconstruct ancestral cell lineages'
    utterance = f'Inspect the matrix and explain it. Optionally {omitted}; skip that independent part if unavailable.'
    def forbidden(**kwargs):
        pytest.fail('Planning executed native science')
    registry = ToolRegistry((replace(build_default_tool_registry().get('inspect_scATAC'), function=forbidden),))
    decision = parse_decision(wire(dict(kind='execute_plan', target='inspect_scATAC',
        delivery=['explanation'], unfulfilled=[omitted])))
    interaction = SimpleNamespace(turn_id='original', utterance=utterance, snapshot={}, submission=None, preparation=None,
                                  base_revision_id=None)
    sessions = SimpleNamespace(_application=SimpleNamespace(registry=registry), _interaction_session_id='session')
    interaction.admitted = admit(sessions, interaction, decision, dict(input_path='/private/input.h5ad'))
    task = planning_task(interaction, SimpleNamespace(interactions=(interaction,)))
    class Model:
        model_id = 'scripted-compound-scope'
        calls = 0
        def complete(self, *, prompt, response_schema):
            self.calls += 1
            payload = json.loads(prompt)
            assert payload['research_context']['task']['unfulfilled'] == [omitted]
            assert payload['research_context']['task']['delivery_status'] == 'deferred'
            assert payload['user_request'] == utterance
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
                dict(step_id='inspect', tool='inspect_scATAC', sources=[], control_dependencies=[])])))
    model = Model()
    with planning_context(ActivePlanningContext('session', None, 0, (), task=task)):
        result = AgentRuntime(planner=LLMPlanner(model), registry=registry).run(
            AgentRequest('request', utterance, interaction.admitted['inputs'], RunMode.PLAN_ONLY))
    assert result.status is RunStatus.PLANNED and model.calls == 1
    state = SimpleNamespace(interactions=(interaction,), active_revision_id='accepted',
        turn=lambda _:SimpleNamespace(status='activated', revision_id='accepted'))
    text = completion_outcome(state, 'original').text
    assert omitted in text and 'not fulfilled' in text
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit(sessions, interaction, replace(decision, unfulfilled=('invented requirement',)), {})


def test_planning_result_projection_includes_recorded_dependencies_without_unrelated_history():
    from agent.orchestration.active_context import ActivePlanningContext
    results = (dict(handle='g0', relations=['current'], derived_from=['g1']),
               dict(handle='g1', relations=['parent'], derived_from=[]),
               dict(handle='g2', relations=['previous_active'], derived_from=[]))
    context = ActivePlanningContext('session', 'captured', 2, (), results, dict(input_results=['g0'], references=['g1']))
    payload = context.public_research_context()
    assert [r['handle'] for r in payload['results']] == ['g0', 'g1']
    assert payload['results'][0]['reusable_inputs'] == []
    with pytest.raises(ValueError, match='unoffered'):
        context.binding('g1')


@pytest.mark.parametrize(('tool', 'name', 'literal', 'value'), [
    ('evaluate_cell_predictions', 'classification_figure', 'Sankey', 'sankey'),
    ('summarize_cell_observations', 'sankey_stages', '["donor","batch"]', None),
])
def test_saved_evaluation_declarations_replay_without_returning_to_active_registry(tool, name, literal, value):
    from types import SimpleNamespace

    from agent.application.dialogue_execution import _validate_argument_record
    from agent.application.session_state import SessionError
    from agent.orchestration.registry import build_default_tool_registry

    argument = dict(tool=tool, argument=name, literal=literal, start=0, end=len(literal))
    if value is not None:
        argument['value'] = value
    admitted = dict(kind='execute', operation='plan', arguments=[argument], inputs={name: value or literal})
    interaction = SimpleNamespace(utterance=literal, preparation=None, snapshot={},
                                  submission={'execution_inputs': {}}, admitted=admitted)
    _validate_argument_record(interaction)
    from agent.orchestration.executor import PlanExecutor, _TraceRecorder
    from agent.orchestration.historical_evaluation import recorded_registry
    from agent.schemas import PlanStep

    registry = build_default_tool_registry()
    assert name not in registry.get(tool).optional_arguments
    arguments = dict(admitted['inputs'], input_path='/accepted/source.h5ad', output_dir='/accepted/result')
    if name == 'sankey_stages':
        arguments['figure'] = 'sankey'
    else:
        arguments['evaluation'] = 'classification'
    recorded = PlanStep(step_id='accepted', tool_name=tool, arguments=arguments)
    reader = recorded_registry(registry, recorded)
    assert PlanExecutor(reader).resolve_unit((recorded,), {}, _TraceRecorder()) == arguments
    with pytest.raises(RuntimeError, match='read-only'):
        reader.get(tool).function(**arguments)
    admitted['inputs'][name] = 'unrecorded'
    with pytest.raises(SessionError, match='Invalid persisted scientific arguments'):
        _validate_argument_record(interaction)
