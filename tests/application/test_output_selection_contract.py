"""Generic actual-plan output admission, with tiny real inspection owners.

Model decisions are scripted contract witnesses, not language qualification.
Exercise malformed multi-step choices on active registered operations.
"""
import json

import pytest

from agent.application import InteractiveAgentApplication
from agent.orchestration import PlanningModelProfile, build_default_tool_registry
from agent.orchestration.executor import PlanExecutor
from agent.providers import PlanningModelFactoryRegistry
from agent.providers.openai_planning import OpenAIPlanningError
from test_prerequisite_planner_handoff import POLICY
from test_service import _tiny_h5ad


PROFILE = PlanningModelProfile('output-selection-test', 'scripted', 'model/output-selection')


def selected(name='cells', step_id='inspect', output_key='n_cells'):
    return dict(name=name, step_id=step_id, output_key=output_key)


def inspection_plan(step_count=1):
    return dict(schema_version=4, decision=dict(kind='plan', steps=[
        dict(step_id='inspect' if index == 0 else 'inspect_again', tool='inspect_scATAC',
             sources=[dict(target='dataset', source=dict(kind='input', input='input_path'))],
             control_dependencies=[]) for index in range(step_count)]))


class OutputModel:
    model_id = PROFILE.model_id

    def __init__(self, outputs, detailed=None, target='inspect_scATAC', *, raw_plan=None):
        self.outputs = outputs
        self.detailed = detailed or inspection_plan()
        self.target = target
        self.raw_plan = raw_plan
        self.calls = []
        self.schemas = []

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        self.calls.append(value)
        self.schemas.append(response_schema)
        if 'turn_schema_version' in value:
            response = dict(turn_schema_version=1,
                            decision=dict(kind='execute_plan', target=self.target))
        elif 'selection_schema_version' in value:
            capabilities = ['processed_inspection'] if self.target == 'inspect_scATAC' else ['embedding_analysis']
            response = dict(selection_schema_version=1,
                            decision=dict(kind='select', capability_ids=capabilities))
        elif 'semantic_prompt_version' in value:
            assert self.target in value['products']
            if isinstance(self.outputs, Exception):
                raise self.outputs
            if self.raw_plan is not None:
                return self.raw_plan
            products = [dict(name=row['name'], step_id=row['step_id'], product=row['output_key'], use=[])
                        for row in self.outputs]
            response = self.detailed
            response['decision'].update(products=products)
        elif 'dialogue_schema_version' in value:
            if value['focus'] == 'outcome':
                from test_response_contracts import OutcomeModel
                return OutcomeModel('Output selection failed.').complete(prompt=prompt, response_schema=response_schema)
            response = dict(support='insufficient_evidence', paragraphs=[dict(kind='limitation',
                text='No interpretation requested.', citations=[], comparisons=[])])
        else:
            raise AssertionError(list(value))
        return json.dumps(response)

    def close(self):
        pass


class TrackingExecutor(PlanExecutor):
    def __init__(self, registry):
        super().__init__(registry)
        self.plans = []

    def execute(self, plan, **kwargs):
        self.plans.append(plan)
        return super().execute(plan, **kwargs)


def submit(tmp_path, outputs, *, steps=1, utterance='Inspect this matrix and retain its cell count.',
           detailed=None, target='inspect_scATAC', companions=None, raw_plan=None):
    registry = build_default_tool_registry()
    model = OutputModel(outputs, detailed or inspection_plan(steps), target,
                        raw_plan=raw_plan)
    executor = TrackingExecutor(registry)
    service = InteractiveAgentApplication(tmp_path / 'workspace',
        model_profiles=(PROFILE,), default_profile_id=PROFILE.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}),
        registry=registry, executor=executor, planning_recovery_policy=POLICY)
    service.create_session('session')
    source = _tiny_h5ad(tmp_path / 'source.h5ad')
    view = service.submit_turn('session', 'first', utterance, expected_generation=0,
        execution_inputs=dict(input_path=str(source)) | (companions or {}))
    return service, model, executor, view


def assert_retained(service, model, executor, view, outputs, steps=1):
    assert view.status == 'succeeded' and view.response.status == 'activated'
    assert len(executor.plans) == 1
    state = service._application.sessions.load('session')
    assert state.generation == 1 and len(state.revisions) == 1
    retained = state.results[0].selections
    assert {s.step_id for s in state.results[0].outputs} == {step.step_id for step in executor.plans[0].steps}
    assert [dict(name=o.name, step_id=o.step_id, output_key=o.output_key) for o in retained] == outputs
    run = service._application.run_store.load(view.run_id)
    assert len(run.steps) == steps and all(step.verification.passed for step in run.steps)
    assert [step.tool_name for step in run.steps] == ['inspect_scATAC'] * steps
    assert not any('output_selection_schema_version' in call for call in model.calls)


def assert_rejected(service, model, executor, view, error_code='PLANNER_OUTPUT_INVALID'):
    assert view.status == 'failed' and view.revision_id is None and view.error is not None
    assert view.error.code == error_code
    state = service._application.sessions.load('session')
    assert not executor.plans and not state.revisions and not state.turns and state.generation == 0
    from agent.orchestration.run_store import RunNotFoundError
    assert view.run_id is None
    with pytest.raises(RunNotFoundError):
        service._application.run_store.load(state.interactions[-1].admitted['request_id'] + ':run')
    assert any('products' in call for call in model.calls)


def test_valid_single_step_selection_activates_exact_offered_output(tmp_path):
    outputs = [selected()]
    service, model, executor, view = submit(tmp_path, outputs)
    assert_retained(service, model, executor, view, outputs)


def test_valid_multi_step_selection_keeps_exact_step_output_pairs(tmp_path):
    outputs = [selected('first_cells'), selected('second_cells', 'inspect_again')]
    service, model, executor, view = submit(tmp_path, outputs, steps=2,
        utterance='Inspect this matrix twice and retain the cell count from each inspection.')
    assert_retained(service, model, executor, view, outputs, steps=2)


def test_unique_names_are_exact_nonblank_strings_without_extra_alias_policy(tmp_path):
    outputs = [selected('Result'), selected('result', 'inspect_again'),
               selected(' Result ', output_key='n_features'), selected('细胞数')]
    service, model, executor, view = submit(tmp_path, outputs, steps=2)
    assert_retained(service, model, executor, view, outputs, steps=2)


def test_duplicate_output_name_is_rejected_across_plan_steps(tmp_path):
    outputs = [selected('cells'), selected('cells', 'inspect_again')]
    assert_rejected(*submit(tmp_path, outputs, steps=2))


def test_output_key_absent_from_offered_step_is_rejected(tmp_path):
    assert_rejected(*submit(tmp_path, [selected(output_key='invented_embedding')]))


@pytest.mark.parametrize('step_id,output_key', [('fabricated_step', 'n_cells'), ('inspect_again', 'resolution')])
def test_fabricated_or_incompatible_step_output_pair_is_rejected(tmp_path, step_id, output_key):
    result = submit(tmp_path, [selected(step_id=step_id, output_key=output_key)], steps=2)
    if step_id == 'fabricated_step':
        assert_rejected(*result)
        return
    service, model, executor, view = result
    assert view.status == 'failed' and view.error.code == 'PLANNER_OUTPUT_INVALID'
    valid, invalid = service._application.sessions.load('session').current_task['operations']
    assert valid['status'] == 'succeeded' and valid['results']
    assert invalid['failure'] == view.error.code
    assert [s.step_id for s in executor.plans[0].steps] == [valid['step_id']]


def test_bounded_subset_does_not_require_retaining_every_offered_field(tmp_path):
    outputs = [selected('requested_feature_count', output_key='n_features')]
    service, model, executor, view = submit(tmp_path, outputs, steps=2,
        utterance='Inspect this matrix twice and retain only the first inspection feature count.')
    assert_retained(service, model, executor, view, outputs, steps=2)
    offered = next(call['products']['inspect_scATAC']['choices'] for call in model.calls if 'products' in call)
    assert len(outputs) < len(offered)


def test_explicit_valid_multi_output_request_preserves_all_selected_results(tmp_path):
    outputs = [selected('cell_count'), selected('feature_count', output_key='n_features')]
    service, model, executor, view = submit(tmp_path, outputs,
        utterance='Inspect this matrix and retain both its cell count and feature count.')
    assert_retained(service, model, executor, view, outputs)


def test_same_offered_pair_with_distinct_names_remains_valid(tmp_path):
    outputs = [selected('count'), selected('requested_alias')]
    service, model, executor, view = submit(tmp_path, outputs)
    assert_retained(service, model, executor, view, outputs)


def test_nonempty_selection_has_no_fixed_capacity(tmp_path):
    assert_rejected(*submit(tmp_path, []))
    outputs = [selected(str(i)) for i in range(45)]
    assert_retained(*submit(tmp_path/'many', outputs), outputs)


@pytest.mark.parametrize('name', ['', '   '])
def test_blank_output_name_remains_rejected(tmp_path, name):
    assert_rejected(*submit(tmp_path, [selected(name)]))


def test_provider_value_error_is_not_reclassified_as_invalid_model_selection(tmp_path):
    assert_rejected(*submit(tmp_path, ValueError('Provider adapter failure.')),
                    error_code='PLANNING_PROVIDER_ERROR')


@pytest.mark.parametrize('code', ['PROVIDER_TIMEOUT', 'PROVIDER_RATE_LIMITED', 'PROVIDER_OUTPUT_MISSING'])
def test_classified_planning_failure_stops_before_execution(tmp_path, code):
    service, model, executor, view = submit(tmp_path, OpenAIPlanningError(
        'private transport diagnostic', code=code, retry_after_seconds=3), steps=2)
    assert_rejected(service, model, executor, view, error_code=code)
    assert 'private transport' not in view.error.message


@pytest.mark.parametrize('raw_plan', [
    'not JSON',
    json.dumps(dict(outputs=[selected()], unoffered_field=True)),
    json.dumps(dict(outputs=[dict(name='cells', step_id='inspect')])),
], ids=['malformed_json', 'extra_envelope_field', 'missing_member_field'])
def test_malformed_or_nonclosed_candidate_response_is_classified_and_rejected(tmp_path, raw_plan):
    assert_rejected(*submit(tmp_path, [], raw_plan=raw_plan))


def test_output_selection_prompt_teaches_generic_semantics_separately_from_validation(tmp_path):
    outputs = [selected()]
    service, model, executor, view = submit(tmp_path, outputs, steps=2)
    assert_retained(service, model, executor, view, outputs, steps=2)
    index = next(i for i, call in enumerate(model.calls) if 'products' in call)
    prompt, schema = model.calls[index], model.schemas[index]
    assert prompt['user_request'] == view.utterance
    offered = prompt['products']['inspect_scATAC']['choices']
    assert {'dataset','n_cells','n_features'} <= set(offered)
    assert not any(key.endswith(('_path', '_sha256')) for key in offered)
    bounds = schema['$defs']['plan_decision']['properties']['products']
    assert bounds['minItems'] == 1 and 'maxItems' not in bounds
    assert 'independently valuable' in ' '.join(prompt['instructions'])


def test_malformed_full_candidate_response_rejected_before_execution(tmp_path):
    # A full-size response with duplicate titles and a fabricated field. The
    # former fixture failed at Registry lookup before reaching selection.
    detailed = inspection_plan()
    steps = detailed['decision']['steps']
    for name in ('second', 'third', 'fourth'):
        steps.append(dict(steps[0], step_id=name))
    outputs = [selected(f'cells {index}', step['step_id'])
               for step in steps for index in range(8)]
    outputs[-1]['output_key'] = 'n_cells},{'
    service, model, executor, view = submit(tmp_path, outputs, detailed=detailed)
    assert_rejected(service, model, executor, view)
    offered = next(call['products']['inspect_scATAC']['choices'] for call in model.calls if 'products' in call)
    assert outputs[-1]['output_key'] not in offered


@pytest.mark.parametrize('keep', [False, True])
def test_comparison_operand_is_independent_of_revision_retention(tmp_path, keep):
    service, model, executor, first = submit(tmp_path, [selected('Previous count')])
    assert first.revision_id
    previous, = service._load('session').revisions[0].outputs
    complete = model.complete
    request = 'Compare cell counts with the previous inspection.'
    if keep:
        request += ' Keep the previous count alongside the new one.'

    def compare(**kwargs):
        payload = json.loads(kwargs['prompt'])
        if 'turn_schema_version' in payload:
            group, = payload['dialogue']['result_groups']
            assert payload['utterance'] == request
            return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                target=group['tool'], comparison=dict(left='new', right=group['handle'], detail=None))))
        if 'semantic_prompt_version' in payload:
            assert payload['user_request'] == request
            task = payload['research_context']['task']
            old, = payload['research_context']['results']
            assert task['comparison']['right'] == old['handle'] and 'retainable' not in task
            assert not task.get('input_results') and task['product_uses'] == ['comparison_result']
            assert 'n_cells' in payload['products'][task['tool']]['choices']
            step = dict(step_id='current', tool=task['tool'], sources=[dict(target='dataset', source=dict(kind='input', input='input_path'))], control_dependencies=[])
            product = dict(step_id=step['step_id'], product='n_cells', name='Current count',
                           use=task['product_uses'])
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[step],
                products=[product])))
        return complete(**kwargs)

    model.complete = compare
    result = service.submit_turn('session', 'next', request, expected_generation=1,
        execution_inputs=dict(input_path=str(tmp_path/'source.h5ad')))
    assert result.revision_id, result
    state = service._load('session')
    turn = state.turn('next')
    current, = turn.selections
    assert current.use == ('comparison_result',)
    assert previous not in turn.outputs
    assert state.revisions[0].outputs == (previous,)
