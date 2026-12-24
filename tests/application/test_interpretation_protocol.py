"""Stable proposals, complete Registry discovery and deterministic admission.

These are offline contract witnesses, not claims about provider understanding.
"""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
import re

import pytest
from agent.application.turn_decisions import (
    IntentError, decision_schema, interpret, parse_decision,
    _interpretation_public,
)
from agent.application.dialogue_execution import (
    scientific_parameters, scientific_capabilities, _bind_arguments, _check_parameter_plan,
)
from agent.application.local_resources import source_ports
from agent.orchestration import build_default_tool_registry, AgentPlan, PlanStep


@pytest.fixture(scope='module')
def registry():
    return build_default_tool_registry()


def context(registry, sources=1):
    return dict(bases={}, relations=['current'], dialogue=dict(outputs=[],
        tools=list(registry.planning_names), scientific_parameters=scientific_parameters(registry),
        capabilities=scientific_capabilities(registry),
        input_roles=[dict(tool=t, port=p) for t, p in source_ports()],
        selected_sources=[dict(source=f'source.{i}', input_type='h5ad') for i in range(sources)],
        source_fields=[dict(source=f'source.{i}', fields=[f'field_{i}_{j}' for j in range(64)], complete=True)
                       for i in range(sources)]))


def accepts(schema, value, root=None):
    """Independent interpreter of the JSON Schema subset used by this protocol."""
    root = schema if root is None else root
    if '$ref' in schema:
        return accepts(root['$defs'][schema['$ref'].split('/')[-1]], value, root)
    if 'anyOf' in schema:
        return any(accepts(s, value, root) for s in schema['anyOf'])
    kind = schema['type']
    if kind == 'object':
        return (type(value) is dict and set(value) == set(schema['required'])
                and all(accepts(s, value[k], root) for k, s in schema['properties'].items()))
    if kind == 'array':
        return (type(value) is list and schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', float('inf'))
                and all(accepts(schema['items'], v, root) for v in value))
    if kind == 'null': return value is None
    types = dict(string=str, integer=int, number=(int, float), boolean=bool)
    if kind == 'integer':
        valid = type(value) is int or type(value) is float and math.isfinite(value) and value.is_integer()
    elif kind == 'number': valid = type(value) in types[kind]
    else: valid = type(value) is types[kind]
    if not valid or 'enum' in schema and value not in schema['enum']: return False
    if kind == 'string':
        return (schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', float('inf'))
                and ('pattern' not in schema or re.search(schema['pattern'], value) is not None))
    return schema.get('minimum', -float('inf')) <= value <= schema.get('maximum', float('inf'))


def execute(arguments, **changes):
    return dict(kind='execute_plan', target='run_scanpy', candidates=[changes.get('target','run_scanpy')],
        embedding_evidence=None, implementation_evidence=None, arguments=arguments, context='none',
        roles=[dict(tool='run_scanpy', port='dataset', source='source.0')], input_results=[], references=[], delivery=[],
        unfulfilled=[], visualization=None, comparison=None, retain_parameters=[], missing_parameters=[]) | changes


def test_read_only_qc_selection_uses_an_exact_accepted_output():
    from agent.application.turn_decisions import ScientificQuestion, ScientificTarget
    question = ScientificQuestion(ScientificTarget('g3'), visualization=dict(kind='qc', source='g3'))
    assert dict(question.visualization) == dict(kind='qc', source='g3')
    for source in ('new', 'source.0', 'g3 unknown'):
        with pytest.raises(ValueError, match='exact accepted QC'):
            ScientificQuestion(ScientificTarget('g3'), visualization=dict(kind='qc', source=source))


def test_marker_activity_visualization_selects_two_exact_accepted_results():
    from agent.application.turn_decisions import ScientificQuestion, ScientificTarget
    drawing=dict(kind='marker_activity_umap',coordinates='g1',activity='g2')
    assert dict(ScientificQuestion(ScientificTarget('g2'),visualization=drawing).visualization)==drawing
    for role in ('coordinates','activity'):
        with pytest.raises(ValueError,match='exact accepted'):
            ScientificQuestion(ScientificTarget('g2'),visualization=dict(drawing,**{role:'new'}))


def interpret_value(value, utterance, public):
    class Model:
        calls = 0
        def complete(self, *, prompt, response_schema):
            self.calls += 1
            assert response_schema == decision_schema(public, utterance=utterance)
            return json.dumps(dict(turn_schema_version=1, decision=value))
    model = Model()
    result = interpret(model, utterance, public)
    assert model.calls == 1
    return result


def test_one_structurally_stable_schema_and_complete_inventory(registry):
    schema = decision_schema()
    frozen = json.dumps(schema, sort_keys=True)
    for count in (0, 1, 2, 8, 16):
        public = context(registry, count)
        before = deepcopy(public)
        projection = _interpretation_public(public, 'Explore the supplied data.')['dialogue']
        capabilities = projection['capabilities']
        assert set(capabilities) == set(registry.planning_names)
        assert len(capabilities) == len(registry.planning_names)
        assert all(row == {'description':registry.get(name).planning.description}
                   for name, row in capabilities.items())
        assert 'input_roles' not in projection
        assert not {'tools','scientific_parameters','parameter_catalog'} & projection.keys()
        assert public == before
        assert json.dumps(decision_schema(), sort_keys=True) == frozen
    def visit(node):
        if isinstance(node, dict):
            if node.get('type') == 'object':
                assert set(node['required']) == set(node['properties']) and node['additionalProperties'] is False
            for value in node.values(): visit(value)
        elif isinstance(node, list):
            for value in node: visit(value)
    visit(schema)
    # Inventory choices and arbitrary source-field growth never enter the schema.
    for word in ('run_scanpy', 'pp.pca', 'source.0', 'field_0_0', 'n_comps'):
        assert word not in frozen



def test_explicit_api_detail_is_exact_without_filtering_discovery(registry, monkeypatch):
    public = context(registry)
    plain = _interpretation_public(public, '对数据降维。')['dialogue']['capabilities']
    assert plain == _interpretation_public(public, 'scanpy.pp.pca n_comps=10')['dialogue']['capabilities']
    calls = []
    class Model:
        def complete(self, *, prompt, response_schema):
            data = json.loads(prompt)
            assert data['dialogue']['capabilities'] == plain
            calls.append(data)
            if len(calls) == 1:
                assert 'details' not in data
                return json.dumps(dict(turn_schema_version=1,decision=dict(kind='inspect_capabilities',
                    requests=[dict(tool='run_scanpy', function='pp.pca')])))
            functions = data['details']['tools']['run_scanpy']['functions']
            assert list(functions) == ['pp.pca']
            parameters = functions['pp.pca']['parameters_by_name']
            assert parameters['n_comps']['description'] and 'n_neighbors' not in parameters
            assert 'members' not in data['details']['tools']['run_scanpy']['parameters']['kwargs']
            return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',
                target='run_scanpy', arguments=[])))
    assert interpret(Model(), '对数据降维。', public).target == 'run_scanpy'
    assert len(calls) == 2


@pytest.mark.parametrize('literal,evidence,utterance', [
    ('10', 'n_comps=10', 'Run scanpy.pp.pca with n_comps=10.'),
    ('10', '10 principal components', 'Run scanpy.pp.pca with 10 principal components.'),
])
def test_complete_protocol_native_declaration_is_grounded_and_bound(registry, literal, evidence, utterance):
    arguments = [dict(tool='run_scanpy', argument='function_name', native_function='pp.pca',
                     literal='pp.pca', evidence='scanpy.pp.pca', value='pp.pca'),
                 dict(tool='run_scanpy', argument='kwargs', native_function='pp.pca',
                      members=[dict(name='n_comps', kind='number', literal=literal, evidence=evidence)])]
    value = execute(arguments)
    assert accepts(decision_schema(), dict(turn_schema_version=1, decision=value))
    decision = interpret_value(value, utterance, context(registry))
    values = _bind_arguments(registry, utterance, {}, decision.arguments)
    assert values['run_scanpy__pp_pca__kwargs'] == {'n_comps': 10}
    plan = AgentPlan('p','r',utterance,(PlanStep('pca','run_scanpy',dict(function_name='pp.pca',kwargs={'n_comps':10})),))
    _check_parameter_plan(registry, plan, dict(inputs=values, arguments=[asdict(d) for d in decision.arguments]), ())


@pytest.mark.parametrize('change', ['tool','argument','function','port','source','member','value','function_member'])
def test_model_strings_never_authorize_invented_or_crossed_identities(registry, tmp_path, change):
    utterance = 'Run scanpy.pp.pca with n_comps=10.'
    argument = dict(tool='run_scanpy',argument='kwargs',native_function='pp.pca',
        members=[dict(name='n_comps',kind='number',literal='10',evidence='n_comps=10')])
    value = execute([argument])
    if change == 'tool': value['target']='invented'
    elif change == 'argument': argument['argument']='invented'
    elif change == 'function': argument['native_function']='tl.invented'
    elif change == 'port': value['roles'][0]['port']='invented'
    elif change == 'source': value['roles'][0]['source']='source.9'
    elif change == 'member': argument['members'][0]['name']='invented'
    elif change == 'value': argument['members'][0]['literal']='11'
    else: argument['members'][0]['name']='n_neighbors'
    import anndata as ad
    import numpy as np
    from agent.application import InteractiveAgentApplication
    from agent.application.local_resources import LocalResourceAdmission
    from agent.providers import PlanningModelFactoryRegistry
    from agent.orchestration import PlanningModelProfile
    source=tmp_path/'source.h5ad'
    ad.AnnData(np.ones((8,8))).write_h5ad(source)
    calls=[]
    from test_response_contracts import OutcomeModel
    outcome_model=OutcomeModel('The supplied proposal could not be admitted.')
    class Model:
        model_id='scripted/proposal-rejection'
        def complete(self, *, prompt, response_schema):
            data = json.loads(prompt)
            if 'clarification' in data:
                return json.dumps(dict(text=data['request']))
            calls.append(json.loads(prompt))
            if data.get('focus')=='outcome':
                return outcome_model.complete(prompt=prompt,response_schema=response_schema)
            if 'semantic_prompt_version' in data:
                assert change=='value', 'Invalid identity reached the Planner'
                # Original exact evidence grounds 10 despite the model's 11.
                # Withhold the candidate here; no native PCA is executed.
                return json.dumps(dict(schema_version=4,decision=dict(kind='unsupported',reason='Controlled candidate withheld.')))
            assert 'turn_schema_version' in calls[-1], 'Invalid proposal reached the Planner'
            return json.dumps(dict(turn_schema_version=1,decision=value))
    profile=PlanningModelProfile('test','scripted','scripted/proposal-rejection')
    root=tmp_path/'workspace'
    app=InteractiveAgentApplication(root,model_profiles=(profile,),default_profile_id='test',approved_source_roots=(tmp_path,),
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda p:Model()}))
    app.create_session('negative')
    local=LocalResourceAdmission(root,approved_source_roots=(tmp_path,))
    record=local.register('data',source,input_type='h5ad',label='data',attribution='simulated')
    group=local.compose_group([record.resource_id],attachment_candidates=True)
    result=app.submit_turn('negative','first',utterance,expected_generation=0,registered_input=group)
    state=app._application.sessions.load('negative')
    assert not state.turns and not state.revisions, result.to_dict()
    assert sum('turn_schema_version' in p for p in calls)==1
    assert sum('semantic_prompt_version' in p for p in calls)==(1 if change=='value' else 0)
    if change=='value':
        assert state.interactions[0].admitted['inputs']['run_scanpy__pp_pca__kwargs']=={'n_comps':10}
    assert result.status in ('failed','clarification')


@pytest.mark.parametrize('source,mode,value,valid', [
    ('source.0','offered','field_0_0',True), ('source.1','offered','field_0_0',False),
    ('source.0','offered','invented',False), ('source.0','literal','field_0_0',True),
    ('source.9','literal','field_0_0',False), ('source.0','literal','different',False),
])
def test_observation_fields_retain_exact_captured_source(registry, source, mode, value, valid):
    utterance='Evaluate against field_0_0.'
    raw=dict(tool='evaluate_cell_clustering',argument='label_key',source=source,mode=mode,value=value,
             literal='field_0_0',evidence='field_0_0')
    public=context(registry,2)
    decision=parse_decision(json.dumps(dict(turn_schema_version=1,decision=execute([raw],target='evaluate_cell_clustering',roles=[]))),utterance=utterance)
    from types import SimpleNamespace
    from agent.application.local_resources import RegisteredInputGroup
    from agent.application.dialogue_execution import _source_field_roles, _argument_fields
    members=[dict(resource_id='local-'+str(i)*64,record_sha256=str(i+2)*64,source_sha256=str(i+4)*64,
                  source_path='/captured/'+str(i)+'.h5ad',input_type='h5ad',label=str(i)) for i in range(2)]
    binding=RegisteredInputGroup(members,{},attachment_candidates=True)
    rows=[row | dict(resource_id=members[i]['resource_id'],source_sha256=members[i]['source_sha256'])
          for i,row in enumerate(public['dialogue']['source_fields'])]
    interaction=SimpleNamespace(snapshot={'dialogue':{'source_fields':rows}},admitted=None)
    def bind():
        roles=_source_field_roles(registry,(),decision.arguments)
        fields=_argument_fields(registry,interaction,binding,roles,declarations=decision.arguments)
        return _bind_arguments(registry,utterance,{},decision.arguments,field_choices=fields)
    if valid: assert bind()['label_key']=='field_0_0'
    else:
        with pytest.raises(ValueError): bind()


def test_missing_field_projection_does_not_authorize_normalized_observation(registry):
    raw=dict(tool='evaluate_cell_clustering',argument='label_key',literal='labels',evidence='labels',
             source='source.0', mode='offered', value='invented')
    utterance='Evaluate against labels.'
    decision=interpret_value(execute([raw],target='evaluate_cell_clustering',roles=[]),utterance,context(registry))
    with pytest.raises(IntentError):
        _bind_arguments(registry,utterance,{},decision.arguments,field_choices={})


def test_clarification_schema_agrees_with_parameter_choice_admission():
    schema=decision_schema()
    for reason,choices,valid in [
        ('unavailable_context',[],True),
        ('unavailable_context',['Run the original analysis'],False),
        ('missing_parameter_value',['run_snapatac2.kwargs'],True),
        ('missing_parameter_value',['Use threshold four'],False),
    ]:
        value=dict(turn_schema_version=1,decision=dict(kind='clarify',reason=reason,choices=choices))
        assert accepts(schema,value)==valid
        if valid:assert parse_decision(json.dumps(value)).reason==reason
        else:
            with pytest.raises(IntentError):parse_decision(json.dumps(value))


def test_resource_answer_schema_cannot_claim_raw_role_pending_handle():
    schema=decision_schema()
    value=dict(turn_schema_version=1,decision=dict(kind='answer_resources',pending='@roles',choice='resource.reference',arguments=[]))
    assert not accepts(schema,value)
    with pytest.raises(IntentError):parse_decision(json.dumps(value))
    value['decision']['pending']='@resources'
    assert accepts(schema,value)
    assert parse_decision(json.dumps(value)).pending=='@resources'


def test_raw_reference_selection_can_bind_an_offered_handle_with_verbatim_researcher_evidence():
    from dataclasses import asdict
    from agent.application.raw_handoff import FragmentsDeclaration
    text='使用原始 Alpha 版本参考，TSS 使用配套注释。'
    declared=asdict(FragmentsDeclaration(resource='resource.alpha'))
    declared['resource_preference']=dict(literal=text,evidence=text)
    raw=dict(turn_schema_version=1,decision=dict(kind='answer_roles',pending='@roles',roles=[],arguments=[],
        fragments=declared,annotation=None,unknown_fields=[]))
    assert accepts(decision_schema(),raw)
    parsed=parse_decision(json.dumps(raw),utterance=text)
    assert parsed.fragments.resource=='resource.alpha'
    assert text[parsed.fragments.resource_preference['start']:parsed.fragments.resource_preference['end']]==text
    raw['decision']['fragments']['resource_preference']=None
    with pytest.raises(IntentError):parse_decision(json.dumps(raw),utterance='继续')


@pytest.mark.parametrize('tool,name,text,items', [
    ('train_pt_model', 'training_genes', '训练：G1、G10、G2。', ['G1', 'G10', 'G2']),
    ('predict_pt_response', 'target_genes', 'Predict G10, G1.', ['G10', 'G1']),
    ('summarize_cell_observations', 'fields', 'Use "A, one" and "B β".', ['A, one', 'B β']),
    ('split_cells', 'counts', '数量为 20、30、20。', ['20', '30', '20']),
    ('enrich_gene_ontology', 'genes', 'Étudier les gènes G1 et G2.', ['G1', 'G2']),
])
def test_ordered_argument_preserves_evidence_and_plan(registry, tool, name, text, items):
    from agent.application.structured_parameters import bound_records
    argument = dict(tool=tool, argument=name, native_function=None, items=items, evidence=text)
    value = execute([argument], target=tool, roles=[])
    public = context(registry)
    assert accepts(decision_schema(public, utterance=text), dict(turn_schema_version=1, decision=value))
    decision = interpret_value(value, text, public)
    assert [text[m.start:m.end] for m in decision.arguments[0].members] == items
    inputs = _bind_arguments(registry, text, {}, decision.arguments)
    assert list(inputs.values()) == [items]
    admitted = dict(inputs=inputs, arguments=[asdict(d) for d in decision.arguments])
    row, = bound_records(admitted, (), registry, current_utterance=text)
    assert row['value'] == items
    plan = AgentPlan('p', 'r', text, (PlanStep('run', tool, {name: items}),))
    _check_parameter_plan(registry, plan, admitted, ())


@pytest.mark.parametrize('items,reason', [
    (['A', 'B'], 'ambiguous_parameter'), (['C'], 'ungrounded_operand'), (['B', 'A'], 'ungrounded_operand')
])
def test_list_requires_unique_ordered_evidence(registry, items, reason):
    text = 'Use A or A with B.'
    argument = dict(tool='summarize_cell_observations', argument='fields', items=items, evidence=text)
    with pytest.raises(IntentError, match=reason):
        interpret_value(execute([argument]), text, context(registry))


def test_list_json_types_scalar_boundary_and_explicit_override(registry):
    literal = '[1, true, "1", "a,b"]'
    row = dict(tool='score_dna_variants', argument='groups', literal=literal, evidence=literal)
    d = interpret_value(execute([row]), literal, context(registry))
    result, = _bind_arguments(registry, literal, {}, d.arguments).values()
    assert json.dumps(result) == literal
    row = dict(tool='train_pt_model', argument='control_label', items=['a', 'b'], evidence='a, b')
    with pytest.raises(IntentError, match='invalid_parameter_value'):
        interpret_value(execute([row]), 'a, b', context(registry))
    row['argument'] = 'training_genes'
    value = execute([row])
    decision = parse_decision(json.dumps(dict(turn_schema_version=1, decision=value)), utterance='a, b',
        authoritative=[dict(tool='train_pt_model', argument='training_genes', value=['b'])])
    assert not decision.arguments


def test_quoted_brackets_stay_scalar_and_long_enumeration_stays_ordered(registry):
    row = dict(tool='summarize_cell_observations', argument='fields')
    text = 'Use "[1]".'
    d = interpret_value(execute([dict(row, literal='[1]', evidence=text)]), text, context(registry))
    assert list(_bind_arguments(registry, text, {}, d.arguments).values()) == ['[1]']
    items = [f'field{i:02}' for i in range(40)]
    text = ', '.join(items)
    d = interpret_value(execute([dict(row, items=items, evidence=text)]), text, context(registry))
    assert list(_bind_arguments(registry, text, {}, d.arguments).values()) == [items]


def test_ordered_argument_keeps_captured_source(registry):
    text = 'Summarize batch, condition and cell_type.'
    items = ['batch', 'condition', 'cell_type']
    tool = 'summarize_cell_observations'
    role = dict(tool=tool, source='source.0', port='dataset')
    argument = dict(role, argument='fields', native_function=None, items=items, evidence=text)
    decision = interpret_value(execute([argument], target=tool, roles=[role]), text, context(registry))
    inputs = _bind_arguments(registry, text, {}, decision.arguments)
    from agent.application.structured_parameters import bound_records
    admitted = dict(inputs=inputs, arguments=[asdict(a) for a in decision.arguments])
    row, = bound_records(admitted, (), registry, current_utterance=text)
    assert row['value'] == items and role.items() <= row.items()


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('collection', [True, False])
def test_prediction_continuation_replay(registry, monkeypatch, tmp_path, explicit, collection):
    from types import SimpleNamespace as NS
    import anndata as ad
    import pandas as pd
    from agent.application.dialogue_execution import _research_intent, _validate_research_intent
    from agent.orchestration.active_context import ActiveContextItem, ActivePlanningContext, planning_context
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.schemas.prior_output import PriorOutputBinding, PriorOutputRef
    from agent.tools.analysis import cell_representation as rep
    from agent.tools.analysis.unified_annotation import Gene, Vocabulary
    from agent.tools._file_identity import checked_file, file_sha256
    genes = 'ARID3A BRF2 CAD CDC5L CEBPB GABPA GATA1 HINFP POLR1D ZNF407'.split()
    text = ('使用刚才训练好的模型，预测对照组细胞分别受到训练时留出的10个基因扰动后的染色质可及性信号。'
            if collection else '使用刚才训练好的模型，预测对照组细胞分别受到 ' + '、'.join(genes) + ' 基因扰动后的染色质可及性信号。')
    query = tmp_path/'filtered.h5ad'
    ad.AnnData(obs=pd.DataFrame(dict(condition=['ctrl', *genes]), index=list('abcdefghijk'))).write_h5ad(query)
    sha = file_sha256(query)
    ids = {gene:f'HGNC:{i}' for i,gene in enumerate(genes,1)}
    base = dict(sha256='b'*64)
    training = dict(model_resource='base', method='epiagent', species='human', assembly='hg38',
        resources=dict(checkpoint=base), source_sha256=sha, condition_column='condition', control_label='ctrl',
        annotation_resources=dict(hgnc='c'*64), held_out=genes, supervised=[], graph=dict(genes=genes,hgnc=ids))
    result = dict(handle='g3', tool=rep.PT_TRAIN, parameters=[], relations=['current'], derived_from=['g2'],
                  collections=rep.training_collections(training))
    filtered = dict(handle='g2',tool='subset_cells',parameters=[],relations=[],derived_from=[])
    groups = [filtered, result]
    interaction = NS(utterance=text, snapshot=dict(dialogue=dict(results=groups)))
    public = context(registry, sources=0)
    public['dialogue']['result_groups'] = groups
    public["dialogue"]["planning_context"] = True
    tool = rep.PT_PREDICT
    ref = dict(result='g3', argument='held_out', consumer_tool=tool, consumer_argument='target_genes')
    literal = dict(tool=tool, argument='target_genes', native_function=None, items=genes, evidence=text)
    wire = execute([] if collection else [literal], target=tool, context='current', roles=[],
                   input_results=['g3','g2'] if explicit else [],
                   retain_parameters=[dict(ref, collection=True, requested_count=10)] if collection else [])
    assert accepts(decision_schema(public, utterance=text), dict(turn_schema_version=1, decision=wire))
    decision = interpret_value(wire,text,public)
    intent = _research_intent(interaction, decision)
    interaction.admitted = dict(tool=tool, arguments=[asdict(d) for d in decision.arguments], **intent)
    _validate_research_intent(interaction)
    settings = _bind_arguments(registry, text, {}, decision.arguments)
    binding = PriorOutputBinding('r3','train',rep.PT_TRAIN,'model','epiagent_pt_model.v1','a'*64,'b'*64,'c'*64)
    model = PriorOutputRef(binding,'manifest_path')
    item = ActiveContextItem('ctx.0',binding,selected=explicit,focused=True)
    entries = [dict(id='base',kind='representation_model',resource=dict(method='epiagent',species='human',
                assembly='hg38',files=dict(checkpoint=base)))]
    monkeypatch.setattr(rep,'library',lambda:NS(entries=lambda:entries, check=lambda e:e['resource']))
    monkeypatch.setattr(rep.OWNERS[rep.PT_TRAIN],'load',lambda path,pin:(dict(training=training),pin))
    monkeypatch.setattr(rep.perturbation_panel,'vocabulary', lambda **_:Vocabulary([Gene(h,g) for g,h in ids.items()]))
    def existing(value):
        if isinstance(value, PriorOutputRef):
            return NS(path='model',sha256=value.binding.manifest_sha256)
        return NS(path=checked_file(query,sha),sha256=sha)
    ctx = NS(tool=NS(name=tool),step_id='predict',properties=lambda *_:{'measurement.X':'fragment_counts'},
        existing=existing, coordinate_context=lambda *a,**k:dict(conflicts=(),species='human',assembly='hg38'),
        selected={}, admitted={}, interaction=NS(submission={}))
    active = ActivePlanningContext('s','v3',3,(item,), (dict(result,reusable_inputs=['ctx.0']),), intent)
    args = dict(input_path=str(query), trained_model_path=model)
    if settings:
        args['target_genes'], = settings.values()
    with planning_context(active):
        prepared = rep.prepare_operation(args,ctx,tool=tool)
        assert prepared['target_genes'] == genes
        assert (prepared['query_population'], prepared['control_label']) == ('by_condition','ctrl')
        assert prepared['trained_model_path'] == model and prepared['input_path'] == str(query)
        if collection:
            other = dict(result,handle='g4',relations=[],reusable_inputs=['ctx.1'])
            groups.append(other)
            ambiguous = dict(wire,retain_parameters=[dict(ref,result='@model',collection=True,requested_count=10)],
                             input_results=[])
            assert accepts(decision_schema(public, utterance=text), dict(turn_schema_version=1,decision=ambiguous))
            choice = _research_intent(interaction,interpret_value(ambiguous,text,public))
            second = ActiveContextItem('ctx.1',replace(binding,run_id='r4'))
            menu = replace(active,items=(replace(item,selected=False),second),results=(*active.results,other),task=choice)
            from agent.application.scientific_context import ScientificContext, accepted
            view = ScientificContext(NS(_application=NS(registry=registry, run_store=None)),
                NS(submission=None),menu.items,dict(context='current'),(),dict(model=[accepted(binding)]),{})
            spec=registry.get(tool)
            port=next(p for p in spec.semantic_planning.consumer_ports if p.name=='model')
            with planning_context(menu):
                _,offers=view.bind(spec,port,{})
                assert len(offers)==2
                chosen,_=view.bind(spec,port,{},answer=offers[1])
                assert rep.prepare_operation(args|chosen,ctx,tool=tool)['target_genes']==genes
            groups.pop()
            training['held_out'] = genes[::-1]
            assert rep.prepare_operation(args,ctx,tool=tool)['target_genes'] == genes[::-1]
            for wrong in [dict(target_genes=genes), dict(trained_model_path=replace(model,binding=replace(binding,run_id='other')))]:
                with pytest.raises(ScientificDiagnostic):
                    rep.prepare_operation(args|wrong,ctx,tool=tool)
            training['held_out'] = genes[:-1]
            with pytest.raises(ScientificDiagnostic, match='contains 9'):
                rep.prepare_operation(args,ctx,tool=tool)
            del training['held_out']
            with pytest.raises(ScientificDiagnostic):
                rep.prepare_operation(args,ctx,tool=tool)
            training['held_out'] = genes
        query.write_bytes(b'changed')
        with pytest.raises(ValueError):
            rep.prepare_operation(args,ctx,tool=tool)
    from agent.application.turn_decisions import RetainedParameter
    with pytest.raises(IntentError) as error:
        _research_intent(interaction, replace(decision,retain_parameters=(RetainedParameter(**ref),)))
    assert error.value.match_count == 0 and error.value.retained_field == 'held_out'


def test_multiple_models_scoped_to_consumer_and_exact_answer(registry):
    from types import SimpleNamespace as NS
    from agent.application.scientific_context import ScientificContext
    from agent.orchestration.active_context import ActiveContextItem
    from agent.schemas.prior_output import PriorOutputBinding
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools.analysis import cell_representation as rep
    def item(i, name):
        binding = PriorOutputBinding(f'r{i}', 'train', name, 'model', rep.OWNERS[name].CONTRACT,
                                     'a'*64, 'b'*64, 'c'*64)
        return ActiveContextItem(f'ctx.{i}', binding)
    items = (item(0,rep.PT_TRAIN),item(1,rep.PT_TRAIN),item(2,rep.CLASSIFIER))
    ctx = ScientificContext(NS(_application=NS(registry=registry,run_store=None)), NS(submission=None),
                            items,dict(context='current'),(),{}, {})
    def model(tool):
        spec=registry.get(tool)
        return spec, next(p for p in spec.semantic_planning.consumer_ports if p.name=='model')
    spec,port=model(rep.PT_PREDICT)
    values,offers=ctx.bind(spec,port,{})
    assert not values and len(offers)==2
    bound,questions=ctx.bind(spec,port,{},answer=offers[1])
    assert not questions and bound['trained_model_path'].binding==items[1].binding
    with pytest.raises(AuthorityError):
        ctx.bind(spec,port,{},answer=dict(offers[1],handle='other'))
    chosen,questions=ctx.bind(*model(rep.PREDICT),{})
    assert not questions and chosen['trained_model_path'].binding==items[2].binding


def test_checkpoint_selection_keeps_digest_literal_grounding(registry):
    from agent.application.turn_decisions import ground_registered_argument
    from agent.tools.analysis.cell_representation import TRAIN

    text = '从最新的检查点继续训练'
    item = dict(tool=TRAIN, argument='resume_checkpoint', literal='latest', evidence=text)
    with pytest.raises(IntentError, match='ungrounded_operand'):
        ground_registered_argument(item, text, registry)
    choice = dict(item, argument='checkpoint_selection', literal='最新的检查点', value='latest')
    grounded = ground_registered_argument(choice, text, registry)
    assert grounded['value'] == 'latest' and text[grounded['start']:grounded['end']] == choice['literal']
    digest = 'a' * 64
    assert ground_registered_argument(dict(item, literal=digest, evidence=digest), digest, registry)['literal'] == digest


@pytest.mark.parametrize('tool,text,argument,expected', [
    ('subset_cells', '保留类型为甲的细胞。', dict(argument='criteria',members=[
        dict(name='field_1',kind='string',literal='类型',evidence='保留类型为甲'),
        dict(name='in_1_1',kind='string',literal='甲',evidence='类型为甲')]),
     {'field_1':'类型','in_1_1':'甲'}),
    ('split_cells', '将数据拆成三个文件。', dict(argument='n_subsets',literal='三个',value='3',evidence='拆成三个文件'), 3)])
def test_requested_definition_supports_grounded_chinese_parameters(registry, tool, text, argument, expected):
    class Model:
        def complete(self, *, prompt, response_schema):
            data = json.loads(prompt)
            if 'details' not in data:
                response = dict(kind='inspect_capabilities', requests=[dict(tool=tool,function=None)])
            else:
                assert set(data['details']['tools']) == {tool}
                parameters = data['details']['tools'][tool]['parameters']
                if tool == 'subset_cells':
                    assert all(term in parameters['criteria']['description']
                               for term in ('field_i', 'in_i_j', 'notna_i','threshold'))
                else:
                    assert parameters['n_subsets']['count'] and 'verbal count' in prompt
                response = execute([dict(argument,tool=tool,native_function=None)],target=tool,
                                   roles=[dict(tool=tool,port='dataset',source='source.0')])
            envelope = dict(turn_schema_version=1,decision=response)
            assert accepts(response_schema,envelope)
            return json.dumps(envelope)
    result = interpret(Model(), text, context(registry), registry=registry)
    assert _bind_arguments(registry,text,{},result.arguments)[argument['argument']] == expected
