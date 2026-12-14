"""Bounded context wire/compiler and backwards-compatible plan identity."""
from dataclasses import replace
import json

import pytest

from agent.schemas import AgentRequest, AgentPlan, PlanStep
from agent.schemas.prior_output import PriorOutputBinding, PriorOutputRef
from agent.schemas.run_state import _decode_plan, fingerprint_plan
from agent.orchestration import build_default_tool_registry
from agent.orchestration.active_context import ActiveContextItem, ActivePlanningContext, planning_context
from agent.orchestration.semantic_prompt import build_semantic_planning_prompt
from agent.orchestration.semantic_wire_v4 import build_semantic_wire_v4_schema, parse_semantic_wire_v4
from agent.orchestration.semantic_compiler import compile_semantic_plan, build_semantic_compiler_contract


def binding():
    return PriorOutputBinding('PRIVATE-RUN:run', 'PRIVATE-STEP', 'run_scanpy',
        'dataset', 'native_matrix_h5ad.v1', '1'*64, '2'*64, '3'*64)


def context():
    return ActivePlanningContext('private-session', 'private-revision', 9,
                                  (ActiveContextItem('ctx.0', binding()),))


def request():
    return AgentRequest('request', 'Scale the current accepted native matrix.',
                        {'output_dir': '/PRIVATE/OUT'})


def wire(handle='ctx.0', target='dataset'):
    return {'schema_version': 4, 'decision': {'kind': 'plan', 'steps': [{
        'step_id': 'selection', 'tool': 'run_scanpy',
        'sources': [{'target': target, 'source': {'kind': 'context', 'handle': handle}},
                    {'target': 'function_name', 'source': {'kind': 'registered_choice', 'choice': 'pp.scale'}}],
        'control_dependencies': []}]}}


def test_scoped_context_private_identity_never_enters_prompts():
    registry = build_default_tool_registry()
    with planning_context(context()):
        b = build_semantic_planning_prompt(request(), registry, visible_tool_names=('run_scanpy',))
        schema = build_semantic_wire_v4_schema(registry, request(), visible_tool_names=('run_scanpy',))
    for value in (b,json.dumps(schema)):
        for private in ('PRIVATE', 'private-session', 'private-revision', '1'*64, '2'*64, '3'*64):
            assert private not in value
    prompt = json.loads(b)
    assert set(prompt['catalog']['tools']) == {'run_scanpy'}
    assert prompt['active_outputs'] == [dict(handle='ctx.0', producer_tool='run_scanpy',
        semantic_type='native_matrix_h5ad.v1', source_port='dataset', verification_mode='scientific-authority.v2')]

    def context_handles(value):
        if isinstance(value, dict):
            if value.get('properties', {}).get('kind', {}).get('enum') == ('context',):
                yield value['properties']['handle']['enum']
            for child in value.values(): yield from context_handles(child)
        elif isinstance(value, (list,tuple)):
            for child in value: yield from context_handles(child)
    assert set(context_handles(schema)) == {('ctx.0',)}


def test_context_lowering_roundtrip_fingerprint():
    registry = build_default_tool_registry()
    with planning_context(context()):
        candidate = parse_semantic_wire_v4(json.dumps(wire()), request(), registry)
        plan = compile_semantic_plan(request(), candidate, registry, build_semantic_compiler_contract(registry))
    assert _decode_plan(plan.to_dict()) == plan
    refs = [a for a in plan.steps[0].arguments.values() if isinstance(a, PriorOutputRef)]
    assert len(refs) == 1 and refs[0].binding == binding()
    assert plan.steps[0].depends_on == ()
    other = replace(binding(), run_id='OTHER:run')
    changed = replace(plan, steps=(replace(plan.steps[0], arguments={
        k: replace(v, binding=other) if isinstance(v, PriorOutputRef) else v
        for k,v in plan.steps[0].arguments.items()}),))
    assert fingerprint_plan(plan) != fingerprint_plan(changed)
    assert fingerprint_plan(_decode_plan(plan.to_dict())) == fingerprint_plan(plan)


def test_canonical_candidate_retains_exact_dynamic_member_after_context_reorder():
    from agent.application.scientific_preparation import _bind_candidate_history
    from agent.orchestration.semantic_compiler import (analyze_candidate, candidate_from_record,
                                                       candidate_record)

    registry = build_default_tool_registry()
    member = replace(binding(), tool_name='split_cells', source_port='dataset_2')
    other_member = replace(member, source_port='dataset_1')
    before = replace(context(), items=(ActiveContextItem('ctx.0', member),
                                       ActiveContextItem('ctx.1', other_member)))
    after = replace(before, items=(ActiveContextItem('ctx.0', other_member),
                                   ActiveContextItem('ctx.1', member)))
    with planning_context(before):
        candidate = parse_semantic_wire_v4(json.dumps(wire()), request(), registry)
        analysis = analyze_candidate(request(), candidate, registry)
        canonical = candidate_from_record(candidate_record(_bind_candidate_history(analysis, registry, before)))
    with planning_context(after):
        plan = compile_semantic_plan(request(), canonical, registry, build_semantic_compiler_contract(registry))
    assert plan.steps[0].arguments['input_path'] == PriorOutputRef(member, 'dataset_2_path')

    unavailable = replace(after, items=after.items[:1])
    with planning_context(unavailable):
        assert analyze_candidate(request(), canonical, registry).error.code == 'PRIOR_OUTPUT_INVALID'
    conflict = replace(after, items=(replace(after.items[0], selected=True), after.items[1]))
    with planning_context(conflict):
        assert analyze_candidate(request(), canonical, registry).error.code == 'EXPLICIT_INPUT_CONFLICT'


@pytest.mark.parametrize('handle,target', [('ctx.99','dataset'), ('ctx.0','output_dir')])
def test_unknown_and_incompatible_context_rejected(handle, target):
    registry = build_default_tool_registry()
    with planning_context(context()), pytest.raises(ValueError):
        candidate = parse_semantic_wire_v4(json.dumps(wire(handle,target)), request(), registry)
        compile_semantic_plan(request(), candidate, registry, build_semantic_compiler_contract(registry))


def test_unoffered_or_injected_exact_identity_rejected():
    registry = build_default_tool_registry()
    with pytest.raises(ValueError): parse_semantic_wire_v4(json.dumps(wire()), request(), registry)
    value = wire()
    value['decision']['steps'][0]['sources'][0]['source']['run_id'] = 'other-session:run'
    with planning_context(context()), pytest.raises(ValueError):
        parse_semantic_wire_v4(json.dumps(value), request(), registry)


def test_old_plan_shape_and_fingerprint_unchanged():
    from agent.schemas import StepOutputRef
    plan = AgentPlan('p','r','legacy', (PlanStep('a','producer', {'path':'/input'}),
        PlanStep('b','consumer',{'value':StepOutputRef('a','value')}, ('a',))))
    expected = {'plan_id':'p','request_id':'r','planner_name':'legacy','steps':[
        {'step_id':'a','tool_name':'producer','arguments':{'path':'/input'},'depends_on':[],'description':None},
        {'step_id':'b','tool_name':'consumer','arguments':{'value':{'$ref':{'step_id':'a','output_key':'value'}}},
         'depends_on':['a'],'description':None}]}
    import hashlib
    assert plan.to_dict() == expected
    assert _decode_plan(expected) == plan
    assert fingerprint_plan(plan) == hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with planning_context(context()): assert plan.to_dict() == expected


def test_weak_verification_mode_never_upgraded():
    with pytest.raises(ValueError): replace(binding(), verification_mode='verified=true')


def test_unicode_step_anchor_matches_existing_session_locator_contract():
    from agent.schemas import StepExecutionResult, StepStatus
    from agent.application.session_state import digest as locator_digest
    from agent.orchestration.prior_outputs import accepted_step_digest
    step = StepExecutionResult('检查', 'inspect_scATAC', StepStatus.SUCCEEDED,
        result={'path': '/数据/样本.h5ad'}, resolved_arguments={'input_path': '/数据/样本.h5ad'})
    assert accepted_step_digest(step) == locator_digest(step.to_dict())


def test_failed_step_offers_only_its_verified_independent_input_port():
    from types import SimpleNamespace
    from agent.schemas import StepOutputRef, StepStatus
    from agent.schemas.run_state import RunLifecycleStatus
    from agent.orchestration.prior_outputs import failed_step_inputs

    registry = build_default_tool_registry()
    source = SimpleNamespace(step_id='first', tool_name='run_scanpy', status=StepStatus.SUCCEEDED,
        verification=SimpleNamespace(passed=True, artifact_authority={'schema_version': 2}),
        result=dict(matrix_path='/data/a', matrix_sha256='a'*64, manifest_path='/data/m', manifest_sha256='b'*64))
    failed = SimpleNamespace(step_id='next', tool_name='run_scanpy', status=StepStatus.FAILED,
                             resolved_arguments={'input_path': '/data/a'})
    planned = SimpleNamespace(step_id='next', tool_name='run_scanpy', depends_on=('first',),
                              arguments={'input_path': StepOutputRef('first', 'matrix_path')})
    state = SimpleNamespace(lifecycle_status=RunLifecycleStatus.FAILED, plan=SimpleNamespace(steps=[planned]),
                            steps=[source, failed])
    assert failed_step_inputs(state, registry) == {('first', 'dataset'): 'matrix_path'}
    for item, key, value in (
        (state, 'lifecycle_status', RunLifecycleStatus.RUNNING),
        (failed, 'resolved_arguments', {'input_path': '/data/other'}),
        (planned, 'arguments', {'input_path': '/data/a'}),
        (planned, 'depends_on', ()),
        (source, 'status', StepStatus.FAILED),
        (source.verification, 'passed', False),
        (source.verification, 'artifact_authority', None),
        (source.verification, 'artifact_authority', {'schema_version': 1}),
        (source, 'result', dict(matrix_path='/data/a')),
    ):
        previous = getattr(item, key)
        setattr(item, key, value)
        assert failed_step_inputs(state, registry) == {}
        setattr(item, key, previous)
