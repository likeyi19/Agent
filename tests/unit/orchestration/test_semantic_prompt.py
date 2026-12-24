"""The provider, editor and compiler agree on the Registry's scientific facts."""
from dataclasses import replace
import inspect
import json

import pytest

from agent.application.dialogue_execution import scientific_capabilities, scientific_parameters
from agent.application.structured_parameters import catalog as editor
from agent.orchestration import (AgentRequest, PlannerError, ToolRegistry, build_default_tool_registry,
    build_semantic_planning_catalog, build_semantic_planning_prompt, build_semantic_wire_v4_schema)
from agent.orchestration.active_context import ActivePlanningContext, planning_context
from agent.orchestration.native_parameters import input_name
from agent.orchestration.planning_scope import PlanningScope
from agent.orchestration.registry import scientific_products
from agent.orchestration.semantic_wire_v4 import parse_semantic_wire_v4


@pytest.fixture(scope='module')
def registry():
    return build_default_tool_registry()


def request(**kwargs):
    return AgentRequest('test', 'Analyze selected cells.', kwargs)


def wire(tool, *pairs):
    sources = [dict(target=target, source=dict(kind='input', input=value)) for target, value in pairs]
    step = dict(step_id='work', tool=tool, sources=sources, control_dependencies=[])
    return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[step])))


def test_every_capability_projects_from_the_same_owner(registry):
    tools = build_semantic_planning_catalog(request(), registry)['tools']
    overview = scientific_capabilities(registry)
    assert tuple(tools) == tuple(overview) == registry.planning_names
    assert set(registry.names()) - tools.keys() == {'invoke_native_function', 'integrate_reference_data'}
    for name, detail in tools.items():
        spec = registry.get(name)
        assert detail['purpose'] == overview[name]['description'] == spec.planning.description
        assert detail.get('conditions', []) == list(spec.planning.conditional_notes)
        for port in spec.input_ports.values():
            target = port.name
            if port.accepted_upstream_types:
                role = detail['inputs'][target]
                assert 'accepts' not in role
                if port.required_lineage:
                    assert role['lineage'] == port.required_lineage.value
            if len(port.members) != 1:
                continue
            field = port.members[0].field_name
            arg = spec.required_arguments.get(field) or spec.optional_arguments[field]
            if arg.planning.planner_choice:
                parameter = detail['parameters'][target]
                assert parameter['planner_choice'] and parameter['choices'] == list(arg.choices)
        for port in spec.semantic_planning.producer_ports:
            if port.selectable:
                assert detail['outputs'][port.name]['type'] == port.semantic_type
                assert scientific_products(spec)[port.name] == port.product_field
                assert detail['outputs'][port.name].get('inherits') == port.lineage_from_port


def test_declared_defaults_and_editor_choices(registry):
    for item in editor(registry):
        tool = registry.get(item['tool'])
        declarations = {row['argument']: row for row in scientific_parameters(registry, [tool.name])}
        signature = inspect.signature(tool.function)
        for row in item['parameters']:
            name = row['argument']
            assert declarations[name].items() <= row.items()
            argument = tool.required_arguments.get(name) or tool.optional_arguments[name]
            assert row['description'] == argument.planning.description
            assert row['required'] == (name in tool.required_arguments)
            if not row['required']:
                assert row['default_when_omitted'] == signature.parameters[name].default
            else:
                assert 'default_when_omitted' not in row
    detail = registry.get('concat_cells').planning_detail['parameters']
    assert detail['join']['default_when_omitted'] == 'inner'
    assert detail['pairwise']['default_when_omitted'] is False
    assert detail['label']['default_when_omitted'] is None
    assert detail['join']['choices'] == ('inner', 'outer')


def test_named_contract_and_private_values(registry):
    req = request(input_path='/private/research.h5ad', metadata={'secret': 'SENSITIVE'},
                  seed=983624102, custom_unknown='private')
    text = build_semantic_planning_prompt(req, registry, selections={"inspect_scATAC": None})
    payload = json.loads(text)
    assert payload['user_request'] == req.prompt
    assert payload['semantic_prompt_version'] == payload['catalog']['semantic_catalog_version'] == 2
    for hidden in ('/private/', 'SENSITIVE', '983624102', 'custom_unknown', 'catalog_format', 'catalog_values',
                   'catalog_keys', 'catalog_phrase', 'output_dir', '_sha256', 'input_7_path', 'dataset_7',
                   'StepOutputRef', 'additionalProperties', '$defs'):
        assert hidden not in text
    detail = payload['catalog']['tools']['inspect_scATAC']
    assert detail['inputs']['dataset']['supplied'] == [dict(input='input_path')]
    assert 'n_cells' in detail['products']


def test_request_isolated_static_definitions_and_determinism(registry):
    assert build_default_tool_registry() is registry
    a = request(input_path='one', species='human')
    b = request(species='mouse', input_path='two')
    reversed_registry = ToolRegistry(tuple(registry.get(k) for k in reversed(registry.names())))
    assert build_semantic_planning_prompt(a, registry) == build_semantic_planning_prompt(b, reversed_registry)
    first = build_semantic_planning_catalog(a, registry)
    first['tools']['inspect_scATAC']['inputs'].clear()
    assert build_semantic_planning_catalog(a, registry) == build_semantic_planning_catalog(b, registry)
    assert 'supplied' not in build_semantic_planning_catalog(request(), registry)['tools']['inspect_scATAC']['inputs']['dataset']
    assert PlanningScope(registry) == PlanningScope(reversed_registry)
    with pytest.raises(TypeError):
        registry.get('inspect_scATAC').planning_detail['inputs']['dataset']['required'] = False


def test_extension_requires_no_family_table_or_prompt_update(registry):
    original = registry.get('inspect_scATAC')
    new = replace(original, name='new_inspection', planning=replace(original.planning,
                  description='Inspect an uploaded dataset.'))
    extended = ToolRegistry(tuple(registry.get(n) for n in registry.names()) + (new,))
    assert extended.get(new.name).input_ports == original.input_ports
    assert new.name in extended.planning_names
    assert scientific_capabilities(extended)[new.name]['description'] == new.planning.description
    data = build_semantic_planning_catalog(request(), extended)
    assert data['tools'][new.name]['outputs']['dataset']['type'] == 'raw_scatac_dataset.v1'
    assert scientific_products(new) == scientific_products(original)
    with pytest.raises(PlannerError):
        PlanningScope(registry).validate(extended)


def test_unknown_or_incomplete_authority_is_rejected(registry):
    with pytest.raises(PlannerError):
        build_semantic_planning_catalog(request(), registry, visible_tool_names=('invoke_native_function',))
    with pytest.raises(ValueError):
        from agent.orchestration.semantic_prompt import capability_details
        capability_details(registry, {'run_scanpy': {'nonexistent'}})


def test_exact_roles_and_atomic_bundles(registry):
    req = request(reference_input_path='a', query_input_path='b', reference_embedding_path='c')
    tools = build_semantic_planning_catalog(req, registry)['tools']
    offers = tools['inspect_scATAC']['inputs']['dataset']['supplied']
    assert {o['input']: o['lineage'] for o in offers} == {
        'reference_input_path': 'reference', 'query_input_path': 'query'}
    role = tools['transfer_cell_labels']['inputs']['reference_embedding']
    assert role['lineage'] == 'reference' and 'supplied' not in role
    req = request(reference_embedding_path='a', reference_cell_ids_path='b', reference_species='mouse',
                  reference_checkpoint_path='private.model')
    role = build_semantic_planning_catalog(req, registry)['tools']['transfer_cell_labels']['inputs']['reference_embedding']
    assert role['supplied'] == [dict(input='reference_embedding_path', lineage='reference')]
    assert 'reference_cell_ids_path' not in json.dumps(role)


def test_ordered_sources_cross_the_adapter_once(registry):
    req = request(input_paths={'source.5': 'b', 'source.9': 'a'})
    names = ('concat_cells',)
    payload = json.loads(build_semantic_planning_prompt(req, registry, visible_tool_names=names))
    role = payload['catalog']['tools']['concat_cells']['inputs']['datasets']
    assert role['ordered'] and role['minimum'] == 2 and 'maximum' not in role
    assert role['supplied'] == [dict(input='source.5'), dict(input='source.9')]
    schema = json.dumps(build_semantic_wire_v4_schema(registry, req, visible_tool_names=names))
    assert 'source.9' not in schema and 'dataset_1' not in schema
    raw = wire('concat_cells', ('datasets', 'source.9'), ('datasets', 'source.5'))
    step, = parse_semantic_wire_v4(raw, req, registry).steps
    assert [s.input_name for s in step.sources] == ['source.9','source.5']
    with pytest.raises(PlannerError):
        parse_semantic_wire_v4(raw, request(input_paths={'source.5':'b'}), registry)
    with pytest.raises(PlannerError):
        parse_semantic_wire_v4(wire('concat_cells', ('dataset_1', 'source.9')), req, registry)


def test_native_function_names_replace_encoded_scopes(registry):
    tool, function = 'run_scanpy', 'pp.scale'
    key = input_name(tool, function, 'kwargs')
    req = request(**{key: {'max_value': 6}})
    text = build_semantic_planning_prompt(req, registry, selections={tool:None})
    assert key not in text and key not in json.dumps(build_semantic_wire_v4_schema(registry, req))
    row = json.loads(text)['catalog']['tools'][tool]['parameters']['kwargs']
    assert row['supplied'] == [dict(input=function)]
    candidate = parse_semantic_wire_v4(wire(tool, ('kwargs', function)), req, registry)
    assert candidate.steps[0].sources[0].input_name == key
    for unoffered in (key, 'pp.pca'):
        with pytest.raises(PlannerError):
            parse_semantic_wire_v4(wire(tool, ('kwargs', unoffered)), req, registry)


def test_conditional_publications_and_dynamic_members(registry):
    catalog = build_semantic_planning_catalog(request(), registry)
    for name in registry.planning_names:
        tool = registry.get(name)
        if tool.native_functions:
            for function, members in tool.native_functions.functions.items():
                row = catalog['tools'][name]['functions'][function]
                assert set(row['parameters_by_name']) == set(members)
                products = scientific_products(tool, dict(function_name=function))
                assert set(row['available_ports']) == set(products).intersection(
                    p.name for p in tool.semantic_planning.producer_ports)
    snap = catalog['tools']['run_snapatac2']['functions']
    assert 'dataset' not in snap['pp.make_fragment_file']['available_ports']
    assert 'fragments' in snap['pp.make_fragment_file']['available_ports']
    assert snap['pp.import_fragments']['outputs']['dataset']['x'] is False
    assert snap['pp.add_tile_matrix']['outputs']['dataset']['x'] is True
    outputs = catalog['tools']['train_rdi_model']['outputs']
    assert outputs['model']['companion'] == 'dataset' and outputs['dataset']['companion'] == 'model'
    split = registry.get('split_cells')
    assert catalog['tools'][split.name]['collection_members']['name'] == split.collection_port.name
    assert tuple(catalog['tools'][split.name]['products']) == ('partition',)
    assert not split.is_collection_member('dataset_99', {'output_collection': []})


def test_task_details_expand_without_excluding_other_science(registry):
    with planning_context(ActivePlanningContext('session', None, 0, (), task={'tool': 'train_rdi_model'})):
        payload = json.loads(build_semantic_planning_prompt(request(), registry))
    tools = payload['catalog']['tools']
    assert set(tools) == {'train_rdi_model'}
    assert 'overview' not in payload['catalog']
    assert tools['train_rdi_model']['parameters']['learning_rate']['description']
    from agent.orchestration.semantic_prompt import capability_details
    tools = capability_details(registry, {'validate_scATAC_feature_space':None,
                                          'run_replicate_differential_accessibility':None})['tools']
    assert 'layer' in tools['validate_scATAC_feature_space']['parameters']['layer_key']['condition']
    assert tools['run_replicate_differential_accessibility']['parameters']['design_type']['required']


def test_discovery_and_detail_requests_keep_the_whole_scope(registry):
    from agent.orchestration import LLMPlanner
    names = ['train_rdi_model', 'subset_cells', 'split_cells', 'inspect_scATAC']
    calls = []
    class Model:
        model_id = 'catalog-test'
        def complete(self, *, prompt, response_schema):
            catalog = json.loads(prompt)['catalog']
            if not calls:
                assert set(catalog['overview']) == set(registry.planning_names)
            assert set(catalog['tools']) == set(names[len(calls)-1:len(calls)] if calls else ())
            assert 'inspect_capabilities' in json.dumps(response_schema)
            calls.append(catalog)
            if len(calls) <= len(names):
                return json.dumps(dict(schema_version=4, decision=dict(kind='inspect_capabilities',
                    requests=[dict(tool=names[len(calls)-1], function=None)])))
            return wire('inspect_scATAC', ('dataset','input_path'))
    acquired = LLMPlanner(Model()).acquire_candidate(request(input_path='/fixture.h5ad'), registry)
    assert acquired.provider_call_count == 5 and not acquired.retry_used and not acquired.repair_used
    assert 'learning_rate' not in json.dumps(calls[0])
    assert 'learning_rate' in calls[1]['tools']['train_rdi_model']['parameters']


def test_mapped_roles_are_independent_of_registration_order(registry):
    from agent.application.local_resources import _group_port
    checked = set()
    for name in registry.planning_names:
        spec = registry.get(name)
        for port in spec.input_ports.values():
            if port.name not in spec.source_input_types or len(port.request_sources) == 1:
                continue
            selected = _group_port(registry, name, port.name)[1]
            swapped = replace(port, request_sources=port.request_sources[::-1])
            reordered = replace(spec, semantic_planning=replace(spec.semantic_planning, consumer_ports=tuple(
                swapped if p == port else p for p in spec.input_ports.values())))
            assert _group_port(ToolRegistry((reordered,)), name, port.name)[1] == selected
            checked.add(name)
    assert {'inspect_scATAC', 'train_pt_model'} <= checked


def test_retired_numbered_arguments_are_read_only(registry):
    from agent.orchestration.historical_evaluation import recorded_registry
    from agent.schemas import PlanStep
    from agent.orchestration.registry import ToolArgumentError
    old = PlanStep('old', 'concat_cells', dict(input_1_path='a',input_2_path='b',output_dir='out'))
    with pytest.raises(ToolArgumentError):
        registry.validate_arguments(old.tool_name, old.arguments)
    reader = recorded_registry(registry, old)
    reader.validate_arguments(old.tool_name, old.arguments)
    with pytest.raises(RuntimeError, match='read-only'):
        reader.get(old.tool_name).function(**old.arguments)


def test_register_and_chain_ordinary_callable():
    from agent.orchestration.registry import ToolSpec, ToolRegistry
    from agent.orchestration import LLMPlanner
    from agent.orchestration.executor import PlanExecutor
    from agent.orchestration.semantic_compiler import (candidate_from_record, candidate_record,
        analyze_candidate, SemanticPlanCandidate, SemanticPlanStep)

    calls = []
    def scale(x: int, *, factor: int = 3):
        """Scale an observation."""
        calls.append((x, factor))
        if factor < 0:
            raise ValueError('Negative scale.')
        return {'scaled': x * factor}

    def collection(values: list[int]):
        return {'size': len(values)}

    with pytest.raises(TypeError, match='scalar'):
        ToolSpec.from_callable(collection, results={'size': (int, 'Count')})

    spec = ToolSpec.from_callable(scale, results={'scaled': (int, 'Scaled count')})
    registry = ToolRegistry((spec,))
    request = AgentRequest('scale', 'Scale twice.', {})
    def operation(name, **sources):
        return dict(step_id=name, tool='scale', control_dependencies=[],
                    sources=[dict(target=k, source=v) for k,v in sources.items()])
    class Model:
        model_id = 'scripted'
        def complete(self, *, prompt, response_schema):
            row = json.loads(prompt)['catalog']['tools']['scale']
            assert row['parameters']['factor']['default_when_omitted'] == 3
            assert row['outputs']['scaled']['description'] == 'Scaled count'
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
                operation('first', x=dict(kind='value', value=4)),
                operation('second', x=dict(kind='step_port', step='first', source_port='scaled'),
                          factor=dict(kind='value', value=2))])))
    plan = LLMPlanner(Model()).plan(request, registry)
    assert 'factor' not in plan.steps[0].arguments
    outcome = PlanExecutor(registry).execute(plan)
    assert not outcome.errors and calls == [(4,3),(12,2)]
    assert outcome.step_results[-1].result['scaled'] == 24
    missing = SemanticPlanCandidate((SemanticPlanStep('a','scale'),))
    assert analyze_candidate(request, candidate_from_record(candidate_record(missing)), registry).disposition.value == 'NEEDS_INPUT'
    from agent.orchestration.semantic_compiler import SemanticValue, compile_semantic_plan
    rejected = SemanticPlanCandidate((SemanticPlanStep('bad','scale',(
        SemanticValue('x', 4), SemanticValue('factor', -1))),))
    restored = candidate_from_record(candidate_record(rejected))
    failed = PlanExecutor(registry).execute(compile_semantic_plan(request, restored, registry))
    assert failed.errors and calls[-1] == (4,-1)
    conflict = analyze_candidate(AgentRequest('explicit', 'Use the supplied factor.', {'factor':9}),
                                 rejected, registry)
    assert conflict.error.code == 'EXPLICIT_PARAMETER_CONFLICT'


def test_model_values_do_not_provide_paths_or_managed_arguments(registry):
    from agent.orchestration.semantic_compiler import (SemanticValue, SemanticPlanCandidate,
                                                      SemanticPlanStep, analyze_candidate)
    candidate = SemanticPlanCandidate((SemanticPlanStep('a', 'inspect_scATAC',
        (SemanticValue('dataset', '/not-authorized'),)),))
    assert analyze_candidate(request(), candidate, registry).error.code == 'INVALID_REQUEST_BINDING'


def test_shared_installed_signature_and_native_omission(registry, monkeypatch):
    from typing import Literal
    from agent.tools.analysis import native_callable as native, native_callable_worker as worker
    from agent.orchestration.semantic_prompt import capability_details
    from agent.orchestration.registry import ToolArgumentError

    def pca(data, n_comps: int | None = None, copy: bool = False,
            svd_solver: Literal['auto', 'arpack'] = 'arpack', dtype='float32'):
        return data, n_comps, copy, svd_solver, dtype

    def ranking(data, groupby: str, max_disp=float('inf')):
        return groupby

    rows = [worker.metadata('pp.pca', pca), worker.metadata('tl.rank_genes_groups', ranking)]
    monkeypatch.setattr(native, 'executable', lambda package: 'isolated-installed-python')
    calls = []
    def run(command, log, **options):
        from pathlib import Path
        calls.append(command)
        Path(command[-1]).write_text(json.dumps(dict(version='fixture', functions=rows)))
        return 0
    monkeypatch.setattr(native, 'run', run)
    native._discover.cache_clear()
    try:
        for fn in ('pp.pca', None, None, 'pp.pca'):
            info = capability_details(registry, {'run_scanpy': {fn} if fn else None})
            functions = info['tools']['run_scanpy']['functions']
            if fn:
                assert set(functions) == {fn}
            else:
                assert functions['tl.rank_genes_groups']['parameters_by_name']['groupby']['required']
            params = functions['pp.pca']['parameters_by_name']
            assert params['copy']['default_when_omitted'] is False
            assert params['n_comps']['nullable'] and params['n_comps']['default_when_omitted'] is None
            assert params['svd_solver']['choices'] == ['auto', 'arpack']
            assert 'types' not in params['dtype']
        assert native.discover('scanpy', 'pp.pca')['functions'] == rows[:1]
        assert native.parameter_metadata('scanpy', 'tl.rank_genes_groups')['max_disp']['native_default'] == 'inf'
        fields = editor(registry, 'run_scanpy', 'pp.pca')[0]['kwargs']
        assert next(f for f in fields if f['argument']=='copy')['default_when_omitted'] is False
        assert len(calls) == 1
        for kwargs in ({}, {'n_comps': None}, {'copy':False}):
            values = dict(function_name='pp.pca', kwargs=kwargs)
            assert registry.validate_arguments('run_scanpy',values,require_complete=False)['kwargs'] == kwargs
        with pytest.raises(ToolArgumentError):
            registry.validate_arguments('run_scanpy',dict(function_name='pp.pca',kwargs={'groupby':'A'}),require_complete=False)
    finally:
        native._discover.cache_clear()


def test_missing_native_signature_is_explicit_and_failed_extraction_is_visible(registry, monkeypatch):
    from agent.tools.analysis import native_callable as native
    monkeypatch.delenv('AGENT_SCIENTIFIC_RESOURCE_ROOT', raising=False)
    monkeypatch.delenv('AGENT_SCANPY_PYTHON', raising=False)
    tool = registry.get('run_scanpy')
    item = tool.native_parameters('pp.pca')['copy']
    assert item['signature_unavailable'] and 'required' not in item and 'default_when_omitted' not in item
    monkeypatch.setattr(native, 'executable', lambda package: 'operator-runtime')
    def failed(command, log, **options):
        log.write_text('worker failed')
        return 1
    monkeypatch.setattr(native, 'run', failed)
    with pytest.raises(ValueError, match='metadata discovery failed'):
        tool.native_parameters('pp.pca')
