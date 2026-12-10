"""SPP compiler boundary: non-executable holes and authoritative graph rejection."""
import json
from dataclasses import replace

import pytest

from agent.schemas import AgentRequest, RunMode
from agent.orchestration import LLMPlanner, build_default_tool_registry
from agent.orchestration.active_context import ActivePlanningContext, planning_context
from agent.orchestration.semantic_compiler import (
    AnalysisDisposition as D, SemanticPlanCandidate as Candidate, SemanticPlanStep as Step,
    SemanticRequestInputSource as Input, SemanticStepOutputSource as Output,
    SemanticRegisteredChoiceSource as Choice, analyze_candidate, compile_semantic_plan,
    build_semantic_compiler_contract, SemanticPlanCompileError, candidate_record, candidate_from_record,
)


@pytest.fixture
def registry():
    return build_default_tool_registry()


def graph():
    return Candidate((Step('inspect', 'inspect_scATAC', (Input('dataset', 'input_path'),)),
        Step('peaks', 'call_scATAC_peaks', (Input('dataset', 'input_path'),)),
        Step('peaks_other', 'call_scATAC_peaks', (Input('dataset', 'input_path'),)),
        Step('pca', 'run_scanpy', (Input('dataset', 'input_path'), Choice('function_name', 'pp.pca')))))


def request(**values):
    return AgentRequest('analysis', 'Analyze my data', dict(input_path='/test/source.h5ad', output_dir='/test/output', **values))


@pytest.mark.parametrize('entrypoint',['acquire_candidate','plan'])
def test_explicit_unsupported_is_terminal_in_candidate_and_full_plan(registry,entrypoint):
    from agent.orchestration.planner import PlannerError
    from agent.orchestration.planning_diagnostics import PlanningDiagnosticStage
    class Model:
        model_id='scripted/terminal-unsupported'
        calls=0
        def complete(self,**kwargs):
            self.calls+=1
            return json.dumps(dict(schema_version=4,decision=dict(kind='unsupported',reason='No supported requested operation.')))
    model=Model()
    with pytest.raises(PlannerError) as caught:
        getattr(LLMPlanner(model),entrypoint)(request(),registry)
    assert caught.value.code=='UNSUPPORTED_REQUEST' and model.calls==1
    assert any(d.stage is PlanningDiagnosticStage.UNSUPPORTED for d in caught.value.diagnostics)
    assert not any(d.code=='PLAN_REPAIR_SCHEDULED' for d in caught.value.diagnostics)


def test_independent_requirements_exact_repeated_steps_and_reanalysis(registry):
    candidate = graph()
    outcome = analyze_candidate(request(), candidate, registry)
    assert outcome.disposition is D.NEEDS_INPUT
    assert [(r.step_id, r.argument) for r in outcome.requirements] == [
        ('peaks', 'effective_genome_size'), ('peaks_other', 'effective_genome_size')]
    assert len({r.requirement_id for r in outcome.requirements}) == 2
    assert not hasattr(outcome, 'plan')
    assert candidate_from_record(candidate_record(candidate)) == candidate
    bindings = {s: dict(effective_genome_size=100, genome_size_basis='explicit test applicability')
                for s in ('peaks', 'peaks_other')}
    complete = analyze_candidate(request(), candidate, registry, bindings=bindings)
    assert complete.disposition is D.COMPLETE
    assert complete.candidate_id == outcome.candidate_id
    strict = compile_semantic_plan(request(), candidate, registry, build_semantic_compiler_contract(registry), bindings=bindings)
    assert strict.steps[1].arguments['effective_genome_size'] == 100
    assert strict.steps[3].arguments['function_name'] == 'pp.pca'
    assert len({s.arguments['output_dir'] for s in strict.steps if 'output_dir' in s.arguments}) == 3


@pytest.mark.parametrize('later,code', [
    (Step('bad', 'run_scanpy', (Output('dataset','peaks','unknown'), Choice('function_name','pp.pca'))), 'WRONG_SOURCE_PORT'),
    (Step('bad', 'run_scanpy', (Input('dataset','absent'), Choice('function_name','pp.pca'))), 'UNKNOWN_REQUEST_INPUT'),
    (Step('bad', 'run_scanpy', (Input('nonexistent','input_path'), Choice('function_name','pp.pca'))), 'UNKNOWN_TARGET_PORT'),
])
def test_missing_scalar_never_hides_later_bad_source(registry, later, code):
    candidate = Candidate((*graph().steps[:2], later))
    outcome = analyze_candidate(request(), candidate, registry)
    assert outcome.disposition is D.INVALID and outcome.error.code == code


def test_cycle_is_invalid_before_missing_scalar(registry):
    candidate = graph()
    candidate = Candidate((replace(candidate.steps[0], control_dependencies=('pca',)),
        *candidate.steps[1:3], replace(candidate.steps[3], control_dependencies=('inspect',))))
    outcome = analyze_candidate(request(), candidate, registry)
    assert outcome.disposition is D.INVALID and outcome.error.code == 'INVALID_SEMANTIC_GRAPH'


def test_null_is_invalid_not_a_missing_value(registry):
    outcome = analyze_candidate(request(effective_genome_size=None), Candidate(graph().steps[1:2]), registry)
    assert outcome.disposition is D.INVALID
    assert analyze_candidate(request(), Candidate(graph().steps[1:2]), registry).disposition is D.NEEDS_INPUT


def test_no_incomplete_plan_even_in_plan_only(registry):
    with pytest.raises(SemanticPlanCompileError):
        compile_semantic_plan(replace(request(), mode=RunMode.PLAN_ONLY), graph(), registry,
                              build_semantic_compiler_contract(registry))


def test_missing_external_source_is_distinct_from_managed_output(registry):
    outcome = analyze_candidate(AgentRequest('empty', 'Inspect', {}), Candidate((Step('inspect', 'inspect_scATAC'),)), registry)
    assert outcome.disposition is D.NEEDS_INPUT
    assert outcome.requirements[0].kind == 'external_input'
    outcome = analyze_candidate(AgentRequest('peaks','Call peaks',{'input_path':'/test.h5ad'}),
                               Candidate(graph().steps[1:2]), registry)
    assert next(r for r in outcome.requirements if r.argument == 'output_dir').kind == 'application'


def test_native_function_cannot_borrow_another_functions_port(registry):
    candidate = Candidate((Step('extract', 'run_snapatac2', (Input('dataset','input_path'),
        Choice('function_name','pp.make_fragment_file'))),
        Step('peaks', 'call_scATAC_peaks', (Output('dataset','extract','dataset'),))))
    outcome = analyze_candidate(request(), candidate, registry)
    assert outcome.disposition is D.INVALID and outcome.error.code == 'WRONG_SOURCE_PORT'


def analyze_answer(registry, candidate, answer, *, recorded=None, scope=None, owner=None):
    step, = candidate.steps
    native = next((source.choice for source in step.sources if isinstance(source, Choice)
                   and source.target_port == 'function_name'), None)
    rows = [dict(step_id=step.step_id, tool=step.tool_name, native_function=native, argument=name,
                 value=value) | (scope or {}) for name, value in (recorded or {}).items()]
    context = ActivePlanningContext('session', None, 0, (), task={'prepared_parameter_values': rows})
    with planning_context(context):
        return analyze_candidate(request(), candidate, registry, bindings={step.step_id: answer},
                                 prepare_inputs=owner)


@pytest.mark.parametrize(('tool', 'function', 'name', 'value'), [
    ('run_scanpy', 'tl.dpt', 'root_group', 'observed_population'),
    ('run_scanpy', 'pp.log1p', 'kwargs', {'base': 2}),
    ('extract_cell_embeddings', None, 'matrix_semantics', 'peak_counts'),
    ('extract_cell_embeddings', None, 'method', 'epiagent'),
    ('extract_cell_embeddings', None, 'species', 'human'),
    ('extract_cell_embeddings', None, 'assembly', 'hg38'),
])
def test_exact_preparation_answer_supplies_scientific_parameter(registry, tool, function, name, value):
    sources = (Input('dataset', 'input_path'),)
    if function:
        sources += (Choice('function_name', function),)
    candidate = Candidate((Step('operation', tool, sources),))
    assert name in registry.get(tool).application_inputs
    seen = []

    def owner(spec, arguments, selected, *, step_id):
        seen.append((spec.name, step_id, arguments.get('function_name'),
                     arguments['input_path'], arguments[name]))
        return arguments

    answer = {name: value}
    outcome = analyze_answer(registry, candidate, answer, recorded=answer, owner=owner)
    assert outcome.error is None
    assert outcome.candidate_id == analyze_candidate(request(), candidate, registry).candidate_id
    assert seen == [(tool, 'operation', function, '/test/source.h5ad', value)]


@pytest.mark.parametrize(('function', 'answer', 'recorded', 'scope'), [
    ('tl.dpt', {'root_group': 'A'}, None, None),
    ('tl.dpt', {'root_group': 'A'}, {'root_group': 'B'}, None),
    ('tl.dpt', {'root_group': 'A'}, {'root_group': 'A'}, {'native_function': 'pp.pca'}),
    ('tl.dpt', {'root_group': 'A'}, {'root_group': 'A'}, {'step_id': 'other'}),
    ('tl.dpt', {'root_cell': 'cell.1'}, {'root_cell': 'cell.1'}, {'step_id': 'other'}),
    ('pp.pca', {'root_group': 'A'}, {'root_group': 'A'}, None),
    ('tl.dpt', {'root_group': 7}, {'root_group': 7}, None),
    ('tl.dpt', {'input_path': '/other.h5ad'}, {'input_path': '/other.h5ad'}, None),
    ('tl.dpt', {'function_name': 'pp.pca'}, {'function_name': 'pp.pca'}, None),
])
def test_answer_overlay_rejects_wrong_value_scope_or_source(registry, function, answer, recorded, scope):
    candidate = Candidate((Step('operation', 'run_scanpy',
                                (Input('dataset', 'input_path'), Choice('function_name', function))),))
    outcome = analyze_answer(registry, candidate, answer, recorded=recorded, scope=scope)
    assert outcome.disposition is D.INVALID
    assert outcome.error.code == 'INVALID_REQUEST_BINDING'
    assert outcome.error.diagnostic_fields['argument_name'] == next(iter(answer))


def test_resource_identifier_cannot_be_supplied_without_a_captured_answer(registry):
    candidate = Candidate((Step('operation', 'extract_cell_embeddings', (Input('dataset', 'input_path'),)),))
    outcome = analyze_answer(registry, candidate, {'model_resource_id': 'unoffered'})
    assert outcome.disposition is D.INVALID
    assert outcome.error.code == 'INVALID_REQUEST_BINDING'


def test_provider_returns_incomplete_candidate_without_repair(registry):
    class Model:
        model_id = 'test'
        calls = 0
        def complete(self, **kwargs):
            self.calls += 1
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=[dict(
                step_id='peaks',tool='call_scATAC_peaks',sources=[dict(target='dataset',source=dict(kind='input',input='input_path'))],
                control_dependencies=[])])))
    model = Model()
    acquired = LLMPlanner(model).acquire_candidate(request(), registry)
    assert acquired.attempt.analysis.disposition is D.NEEDS_INPUT
    assert acquired.preflight is None
    assert acquired.provider_call_count == model.calls == 1
    assert not hasattr(acquired.attempt, 'plan')
