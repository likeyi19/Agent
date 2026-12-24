import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.application.turn_decisions import NativeArgument, admit_scientific_argument, ground_registered_argument
from agent.orchestration import build_default_tool_registry
from agent.orchestration.active_context import ActivePlanningContext, planning_context
from agent.orchestration.semantic_compiler import (SemanticPlanCandidate, SemanticPlanStep,
    SemanticRegisteredChoiceSource, analyze_candidate)
from agent.orchestration.semantic_wire_v4 import build_semantic_wire_v4_schema, parse_semantic_wire_v4
from agent.schemas import AgentRequest
from agent.tools._file_identity import file_sha256
from agent.tools.analysis.native_matrix import SCANPY
from agent.tools.analysis.peak_h5ad import read_axis_names

from test_execution_consolidation import _scanpy_runtime


@pytest.mark.parametrize('literal,expected', [('3%', .03), ('7％', .07), ('0.07', .07)])
def test_fraction_literal_is_grounded_and_scoped(literal, expected):
    text = f'选取至少{literal}细胞中可及的位点。'
    registry = build_default_tool_registry()
    spec = registry.get('run_scanpy').optional_arguments['minimum_cell_proportion']
    row = ground_registered_argument(dict(tool='run_scanpy', argument='minimum_cell_proportion',
        literal=literal, evidence=text, native_function='pp.filter_genes'), text, registry)
    assert admit_scientific_argument(NativeArgument(**row), text, spec) == expected


@pytest.mark.parametrize('text, quote, inputs, expected', [
    ('以 7％ 为可及细胞比例门槛。', ('7％', '以 7％ 为可及细胞比例门槛。'), {}, .07),
    ('Use a prevalence floor of 13%.', ('13%', 'a prevalence floor of 13%'), {}, .13),
    ('Keep features accessible in at least 13% of cells.', None, {}, None),
    ('Use a prevalence floor of 13%.', ('13%', 'a different input'), {}, None),
    ('Use a prevalence floor of 13%.', None, {'minimum_cell_proportion': .2}, .2),
    ('Filter using min_cells=4.', None, {'kwargs': {'min_cells': 4}}, 'native'),
    ('Filter using max_cells=4.', None, {'kwargs': {'max_cells': 4}}, 'native'),
    ('Filter using min_counts=4.', None, {'kwargs': {'min_counts': 4}}, 'native'),
    ('Filter using max_counts=4.', None, {'kwargs': {'max_counts': 4}}, 'native'),
])
def test_prepare_selected_threshold(text, quote, inputs, expected):
    import json
    registry = build_default_tool_registry()
    request = AgentRequest('request', text, dict(input_path='/measured.h5ad', output_dir='/output', **inputs))
    sources = [dict(target='function_name', source=dict(kind='registered_choice', choice='pp.filter_genes'))]
    if quote is not None:
        sources.append(dict(target='minimum_cell_proportion',
                            source=dict(kind='parameter_quote', literal=quote[0], evidence=quote[1])))
    response = dict(schema_version=4, decision=dict(kind='plan', steps=[
        dict(step_id='filter', tool='run_scanpy', control_dependencies=[], sources=sources)]))
    context = ActivePlanningContext('session', None, 0, (), parameter_utterance=text)
    with planning_context(context):
        if quote is not None:
            assert 'parameter_quote' in build_semantic_wire_v4_schema(registry, request)['$defs']
        candidate = parse_semantic_wire_v4(json.dumps(response), request, registry)
        analysis = analyze_candidate(request, candidate, registry)
    if expected is None:
        assert analysis.disposition.value == 'NEEDS_INPUT'
        assert [(row.step_id, row.argument) for row in analysis.requirements] == [('filter', 'minimum_cell_proportion')]
    else:
        assert analysis.disposition.value == 'COMPLETE', analysis.error
        arguments = analysis.operations[0].arguments
        if expected == 'native':
            assert arguments['kwargs'] == inputs['kwargs'] and 'minimum_cell_proportion' not in arguments
        else:
            assert arguments['minimum_cell_proportion'] == expected


def test_conflicting_parameter_values_require_exact_confirmation():
    from dataclasses import replace
    from agent.orchestration.semantic_compiler import SemanticQuotedParameter

    registry = build_default_tool_registry()
    text = 'Set the prevalence floor to 13%.'
    candidate = SemanticPlanCandidate((SemanticPlanStep('filter', 'run_scanpy', (
        SemanticRegisteredChoiceSource('function_name', 'pp.filter_genes'),
        SemanticQuotedParameter('minimum_cell_proportion', '13%', text))),))
    request = AgentRequest('request', text, dict(input_path='/measured.h5ad', output_dir='/output'))
    row = dict(tool='run_scanpy', argument='minimum_cell_proportion', native_function='pp.filter_genes')
    setting = dict(row, value=.2, input_name='run_scanpy__pp_filter_genes__minimum_cell_proportion')
    context = ActivePlanningContext('session', None, 0, (), task=dict(parameter_overrides=[setting]),
                                    parameter_utterance=text)
    with planning_context(context):
        analysis = analyze_candidate(request, candidate, registry)
        question, = analysis.requirements
        assert analysis.disposition.value == 'NEEDS_INPUT'
        assert question.step_id == 'filter' and question.choices == (.2, .13)
    answer = dict(row, step_id='filter', value=.13)
    with planning_context(replace(context, task=dict(context.task, prepared_parameter_values=[answer]))):
        analysis = analyze_candidate(request, candidate, registry, bindings={'filter': {row['argument']: .13}})
        assert analysis.disposition.value == 'COMPLETE'
        assert analysis.operations[0].arguments[row['argument']] == .13


def test_interpreter_preserves_only_grounded_numeric_disagreement_with_structured_input():
    from dataclasses import asdict
    import json
    from types import SimpleNamespace
    from agent.application.structured_parameters import parameter_projection
    from agent.application.turn_decisions import ExplicitArgument, parse_decision

    registry = build_default_tool_registry()
    text = 'Use 13% as the prevalence floor.'
    setting = ExplicitArgument('run_scanpy', 'minimum_cell_proportion', .2, native_function='pp.filter_genes')
    for evidence, expected in ((text, [.2, .13]), ('a different input', [.2])):
        proposal = dict(tool=setting.tool, argument=setting.argument, native_function=setting.native_function,
                        literal='13%', evidence=evidence)
        decision = parse_decision(json.dumps(dict(turn_schema_version=1, decision=dict(
            kind='execute_plan', target='run_scanpy', arguments=[proposal]))),
            utterance=text, authoritative=[asdict(setting)])
        inputs = {'run_scanpy__pp_filter_genes__minimum_cell_proportion': .2}
        admitted = dict(inputs=inputs, arguments=[asdict(item) for item in (*decision.arguments, setting)])
        interaction = SimpleNamespace(utterance=text, admitted=admitted, preparation=None, submission=None)
        rows, _ = parameter_projection(admitted, (), registry, interaction=interaction)
        assert [row['value'] for row in rows] == expected


@pytest.mark.parametrize('n,subset_size,proportion,minimum', [
    (100, None, .07, 7), (2034, None, .03, 62), (7, None, 0, 0), (7, None, 1, 7), (100, 60, .07, 5),
])
def test_native_prevalence_filter_preserves_values_and_exact_axes(tmp_path, monkeypatch, n, subset_size,
                                                                 proportion, minimum):
    _scanpy_runtime(monkeypatch)
    path = tmp_path / 'source.h5ad'
    features = ['peak-Z', 'peak-C', 'peak-D', 'peak-A', 'peak-B']
    values = np.zeros((n, len(features)), dtype=np.float32)
    values[:max(0, minimum-1), 0] = 9
    values[:minimum, 1] = 2
    values[:, 2] = -3
    values[:min(n, minimum+1), 3] = 1
    cells = [f'cell-{i}' for i in range(n, 0, -1)]
    ad.AnnData(sparse.csr_matrix(values), obs=pd.DataFrame(index=cells),
               var=pd.DataFrame(index=features)).write_h5ad(path)
    before = file_sha256(path)
    arguments = dict(input_path=str(path), output_dir=str(tmp_path / 'filtered'),
                     function_name='pp.filter_genes', minimum_cell_proportion=proportion)
    if subset_size is not None:
        arguments['cell_subset'] = {'positions': list(range(subset_size))}
    result = SCANPY._execute(arguments)
    effective_values = values[:subset_size]
    selection = (effective_values > 0).sum(axis=0) >= minimum
    assert read_axis_names(result['matrix_path'], 'var') == np.asarray(features)[selection].tolist()
    filtered = ad.read_h5ad(result['matrix_path'])
    assert filtered.obs_names.tolist() == cells[:subset_size]
    np.testing.assert_array_equal(filtered.X.toarray(), effective_values[:, selection])
    assert result['source_identity']['sha256'] == file_sha256(path) == before
    evidence = result['parameters']['feature_selection']
    assert evidence['min_cells'] == minimum and evidence['n_observations'] == len(effective_values)
    assert evidence['minimum_cell_proportion'] == proportion
