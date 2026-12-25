"""DS-1 observation binding and publication against direct AnnData indexing."""

from tests.argument_examples import literal_values
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.application import subset_preparation
from agent.orchestration.registry import build_default_tool_registry
from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificInputRequired
from agent.tools.analysis import cell_subsetting


@pytest.fixture
def source(tmp_path):
    obs = pd.DataFrame({
        'sample': pd.Categorical(['A', 'B', 'A', None, 'C', 'B'], categories=['A', 'B', 'C', 'unused']),
        'alternate': pd.Categorical(['B', 'A', 'C', None, 'C', 'B']),
        'depth': [2., 3., 5., 7., np.nan, 9.],
        'flag': pd.array([True, False, None, True, False, True], dtype='boolean'),
    }, index=list('zaybxc'))
    data = ad.AnnData(sparse.csr_matrix(np.arange(24).reshape(6, 4)), obs=obs)
    data.var['feature_name'] = ['f1', 'f2', 'f3', 'f4']
    data.layers['counts'] = data.X.copy()
    data.obsm['X_embedding'] = np.arange(18, dtype=np.float32).reshape(6, 3)
    data.obsp['connectivities'] = sparse.csr_matrix(np.arange(36).reshape(6, 6))
    data.uns['notes'] = {'key': 'source'}
    data.uns['paga'] = {'groups': 'sample'}
    data.raw = data
    path = tmp_path / 'source.h5ad'
    data.write_h5ad(path)
    return path


@pytest.fixture(scope='module')
def registry():
    return build_default_tool_registry()


def prepared(registry, path, criteria, selections=None):
    tool = registry.get(cell_subsetting.TOOL)
    context = OperationPreparationContext(tool, 'filter', registry, {}, {}, {}, [], None, None)
    return subset_preparation.prepare_operation(dict(input_path=str(path), criteria=criteria,
                                                    selections=selections or {}), context)


def assert_equal(actual, expected):
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    pd.testing.assert_frame_equal(actual.var, expected.var)
    for slot in ('layers', 'obsm', 'obsp', 'varm', 'varp'):
        left, right = getattr(actual, slot), getattr(expected, slot)
        assert list(left) == list(right)
        for key in left:
            np.testing.assert_array_equal(left[key].toarray() if sparse.issparse(left[key]) else left[key],
                                          right[key].toarray() if sparse.issparse(right[key]) else right[key])
    if expected.X is None:
        assert actual.X is None
    else:
        assert sparse.issparse(actual.X)
        np.testing.assert_array_equal(actual.X.toarray(), expected.X.toarray())
    if expected.raw is not None:
        pd.testing.assert_frame_equal(actual.raw.var, expected.raw.var)
        np.testing.assert_array_equal(actual.raw.X.toarray(), expected.raw.X.toarray())
    assert actual.uns == expected.uns


@pytest.mark.parametrize(('criteria', 'indices'), [
    ({'field_1': 'sample', 'isna_1': True}, [3]),
    ({'field_1': 'depth', 'notna_1': True}, [0, 1, 2, 3, 5]),
    ({'field_1': 'flag', 'isna_1': True}, [2]),
    ({'field_1': 'sample', 'notna_1': True, 'out_1_1': 'C', 'field_2': 'depth', 'gt_2': 4}, [2, 5]),
    ({'field_1': 'sample', 'in_1_1': 'A'}, [0, 2]),
    ({'field_1': 'sample', 'in_1_1': 'B', 'in_1_2': 'A'}, [0, 1, 2, 5]),
    ({'field_1': 'sample', 'out_1_1': 'B'}, [0, 2, 3, 4]),
    ({'field_1': 'sample', 'in_1_1': 'B', 'field_2': 'sample', 'in_2_1': 'A'}, [0, 1, 2, 5]),
    ({'field_1': 'depth', 'ge_1': 5}, [2, 3, 5]),
    ({'field_1': 'sample', 'in_1_1': 'B', 'field_2': 'depth', 'gt_2': 3}, [5]),
    ({'field_1': 'flag', 'in_1_1': True}, [0, 3, 5]),
    ({'field_1': 'depth', 'lt_1': 0}, []),
])
def test_native_output_matches_indexing(tmp_path, source, registry, criteria, indices):
    original = ad.read_h5ad(source)
    result = cell_subsetting._execute(prepared(registry, source, criteria) |
                                    {'output_dir': str(tmp_path / 'output')}, 'test')
    assert result['n_original_cells'] == original.n_obs
    assert result['n_cells'] == len(indices)
    assert result['retained_proportion'] == len(indices) / original.n_obs
    assert_equal(ad.read_h5ad(result['matrix_path']), original[indices, :].copy())
    assert result['parameters']['inherited_graphs'] == ['connectivities']
    assert result['result_slots'] == []
    assert_equal(ad.read_h5ad(source), original)


def test_embedding_only_sequence_and_equivalent_fields(tmp_path, source, registry):
    original = ad.read_h5ad(source)
    data = ad.AnnData(obs=original.obs.copy(), obsm=dict(original.obsm))
    data.obs['alternate'] = data.obs['sample'].copy()
    embedding = tmp_path / 'embedding.h5ad'
    data.write_h5ad(embedding)
    first = cell_subsetting._execute(prepared(registry, embedding, {'in_1_1': 'A'}) |
                                    {'output_dir': str(tmp_path / 'first')}, 'first')
    assert first['parameters']['filters'][0]['field'] == 'sample'
    second = cell_subsetting._execute(prepared(registry, first['matrix_path'],
        {'field_1': 'sample', 'in_1_1': 'A', 'field_2': 'depth', 'gt_2': 2}) |
                                     {'output_dir': str(tmp_path / 'second')}, 'second')
    assert_equal(ad.read_h5ad(second['matrix_path']), ad.read_h5ad(embedding)[[2], :].copy())
    assert second['source_identity']['sha256'] == first['matrix_sha256']
    assert registry.get('subset_cells').native_functions is None


def test_actual_field_choices_category_choices_and_numeric_threshold(source, registry):
    with pytest.raises(ScientificInputRequired) as ambiguous:
        prepared(registry, source, {'in_1_1': 'A'})
    req, = ambiguous.value.requirements
    assert req.choices == ('sample', 'alternate')
    assert req.member == 'field_1'
    with pytest.raises(ScientificInputRequired) as absent:
        prepared(registry, source, {'field_1': 'missing', 'in_1_1': 'A'})
    assert absent.value.requirements[0].applicability['subset_missing'] == 'missing'
    with pytest.raises(ScientificInputRequired) as unmatched:
        prepared(registry, source, {'field_1': 'sample', 'in_1_1': 'unused'})
    req, = unmatched.value.requirements
    assert req.applicability['subset_missing'] == 'unused'
    assert req.applicability['multiple_selection'] == (
        {'value': '"A"', 'label': 'A (2)', 'confirmation_label': 'A'}, {'value': '"B"', 'label': 'B (2)', 'confirmation_label': 'B'},
        {'value': '"C"', 'label': 'C (1)', 'confirmation_label': 'C'})
    assert prepared(registry, source, {'field_1': 'sample'}, {'in_1': ['"A"', '"C"']})['filters'] == [
        {'field': 'sample', 'mode': 'in', 'values': ['A', 'C']}]
    with pytest.raises(ScientificInputRequired) as threshold:
        prepared(registry, source, {'field_1': 'depth', 'gt_1': 'greater than'})
    assert threshold.value.requirements[0].applicability['value_types'] == ('int', 'float')
    assert prepared(registry, source, {'field_1': 'depth', 'gt_1': 'greater than'}, {'gt_1': 4.5})['filters'] == [
        {'field': 'depth', 'mode': 'gt', 'threshold': 4.5}]


def test_research_accepts_subset_and_resolves_current_and_explicit_sources(tmp_path, registry, source, monkeypatch):
    import json

    from agent.application import InteractiveAgentApplication
    from agent.orchestration import PlanningModelProfile
    from agent.providers import PlanningModelFactoryRegistry
    from agent.tools import _native_process

    class Model:
        model_id = 'cell-subset-regression'
        target = 'subset_cells'
        mode = 'upload'

        def complete(self, *, prompt, response_schema):
            public = json.loads(prompt)
            if 'turn_schema_version' in public:
                decision = dict(kind='execute_plan', target=self.target,
                                context='new' if self.mode == 'upload' else 'current')
                if self.mode == 'upload':
                    self.handle, = public['dialogue']['current_turn_sources']
                    decision['input_files'] = [self.handle]
                else:
                    dialogue = public['dialogue']
                    result = (next(r for r in dialogue['result_groups'] if r['handle'] in dialogue['selected_input_results'])
                              if dialogue.get('selected_input_results') else dialogue['result_groups'][-1])
                    self.handle = result['handle']
                    decision['input_results'] = [self.handle]
                return json.dumps(dict(turn_schema_version=1, decision=decision))
            if 'semantic_prompt_version' in public:
                source = dict(kind='input', input=self.handle) if self.mode == 'upload' else dict(kind='context',handle=self.handle)
                inputs = [dict(target='dataset', source=source)]
                if self.target == 'summarize_cell_observations':
                    assert {'sample', 'depth'} <= set(public['research_context']['results'][0]['cell_capabilities']['obs_fields'])
                    inputs.extend(dict(target=k,source=dict(kind='observation',handle=self.handle,argument='obs.' + v))
                                  for k,v in [('groupby','sample'),('value_field','depth')])
                    inputs.append(dict(target='statistic', source=dict(kind='registered_choice', choice='mean')))
                step = dict(step_id='subset', tool=self.target, sources=inputs, control_dependencies=[])
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan',
                products=[dict(name='cells',step_id='subset',product='statistics' if self.target == 'summarize_cell_observations' else 'dataset',use=[])], steps=[step])))
            raise AssertionError('Prose is outside this test')

        def close(self):
            pass

    model = Model()
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    app = InteractiveAgentApplication(tmp_path/'workspace', registry=registry, approved_source_roots=(tmp_path,),
        model_profiles=(PlanningModelProfile('offline', 'scripted', model.model_id),),
        default_profile_id='offline', planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
    app.create_session('session')
    registered = app.resources.register('dataset', source, input_type='h5ad', label='Original H5AD',
                                        session_id='session', attribution='DS-1 regression')
    group = app.resources.compose_group([registered.resource_id], attachment_candidates=True)

    def submit(turn, generation, criteria, **kwargs):
        return app.submit_turn('session', turn, 'Select the requested population.', expected_generation=generation,
            parameter_overrides=[dict(step_id='subset',tool=model.target, argument='criteria', value=criteria)], **kwargs)

    def accepted(result):
        assert result.status == 'succeeded', result.to_dict()
        state = app._application.sessions.load('session')
        revision = next(row for row in state.revisions if row.revision_id == result.revision_id)
        step, = app._application.run_store.load(revision.run_id).steps
        return revision, step

    first, first_step = accepted(submit('first', 0, {'field_1': 'sample', 'in_1_1': 'A', 'in_1_2': 'B'},
        attachment_ids=[registered.resource_id], registered_input=group))
    assert first_step.result['n_cells'] == 4
    model.mode = 'current'
    question = submit('question', 1, {'field_1': 'sample'})
    assert question.status == 'clarification', question.to_dict()
    choice, = [row for row in question.clarification_choices if row.get('multiple_selection')]
    assert [row['label'] for row in choice['multiple_selection']] == ['A (2)', 'B (2)']
    continuation = app.submit_turn('session', 'choose', '', expected_generation=1,
        clarification_choice=dict(question_turn_id='question', handle=choice['handle']),
        parameter_overrides=[dict(tool=model.target, step_id=choice['step_id'], argument='selections',
                                  value={'in_1': ['"B"']})])
    second, second_step = accepted(continuation)
    assert continuation.to_dict()['preparation_answers'] == [dict(label='sample', selected_labels=['B'])]
    assert second_step.result['n_original_cells'] == 4
    assert second_step.result['n_cells'] == 2
    assert second_step.result['source_identity']['sha256'] == first_step.result['matrix_sha256']
    output = first.outputs[0]
    _, explicit_step = accepted(submit('historical', 2, {'field_1': 'sample', 'in_1_1': 'A'},
        selected_results=[dict(revision_id=first.revision_id, output_name=output.name,
                               accepted_step_sha256=output.accepted_step_sha256)]))
    assert explicit_step.result['source_identity']['sha256'] == first_step.result['matrix_sha256']
    assert explicit_step.result['n_cells'] == 2
    assert isinstance(explicit_step.resolved_arguments['input_path'], str)
    model.mode = 'upload'
    original, original_step = accepted(submit('original', 3, {'field_1': 'sample', 'in_1_1': 'C'},
        attachment_ids=[registered.resource_id], registered_input=group))
    assert original_step.result['source_identity']['sha256'] == registered.source_sha256
    assert original_step.result['n_original_cells'] == 6
    from agent.orchestration.prior_outputs import bind_output
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, validate_input_properties
    from agent.schemas import PriorOutputRef
    sessions = app._application.sessions
    binding = bind_output(app._application.run_store, registry, original.run_id, original_step.step_id, 'dataset')
    selected = PriorOutputRef(binding=binding, output_key='matrix_path')
    scope = OperationPreparationContext(registry.get('run_scanpy'), 'plot', registry, {},
                                       {}, {}, [], sessions, None)
    props = scope.properties(selected, ('uns.paga', 'uns.notes', 'obsm.X_embedding', 'obs.depth'))
    assert props == {'uns.paga': False, 'uns.notes': True, 'obsm.X_embedding': True, 'obs.depth': 'numeric'}
    with pytest.raises(ScientificDiagnostic, match='uns.paga'):
        validate_input_properties(dict(input_path=selected, function_name='pl.paga'), scope)
    assert ad.read_h5ad(original_step.result['matrix_path']).uns['paga']['groups'] == 'sample'
    model.mode, model.target = 'current', 'summarize_cell_observations'
    _, statistics = accepted(app.submit_turn('session', 'summarize', 'Summarize depth by sample.',
                                               expected_generation=4))
    assert statistics.resolved_arguments['input_path'] == original_step.result['matrix_path']
    assert (statistics.resolved_arguments['groupby'], statistics.resolved_arguments['value_field']) == ('sample', 'depth')
    after = sessions.load('session')
    assert original in after.results


@pytest.mark.parametrize('mode', ['in', 'out'])
def test_grounded_filters_have_no_group_or_category_cap(tmp_path, registry, mode):
    from agent.application.turn_decisions import ArgumentMember, StructuredArgument, admit_scientific_argument

    labels = [f'G{index:02d}' for index in range(1, 15)]
    # An explicitly named metadata column should be usable even when its name
    # is withheld by the general presentation privacy filter.
    obs = pd.DataFrame({'path': pd.Categorical(labels * 2)}, index=[f'c{index}' for index in range(28)])
    for index in range(1, 7):
        obs[f'qc{index}'] = index + 1
        obs.loc[f'c{index-1}', f'qc{index}'] = index
    original = ad.AnnData(sparse.csr_matrix(np.arange(56).reshape(28, 2)), obs=obs)
    source = tmp_path/'large-filter.h5ad'
    original.write_h5ad(source)
    operands = [('field_1', 'path', 'string')] + [
        (f'{mode}_1_{index}', label, 'string') for index, label in enumerate(labels[:10], 1)]
    for index in range(1, 7):
        operands.extend(((f'field_{index+1}', f'qc{index}', 'string'),
                         (f'gt_{index+1}', str(index), 'number')))
    parts, members, start = [], [], 0
    for name, literal, kind in operands:
        parts.append(literal)
        members.append(ArgumentMember(name, kind, literal, start, start + len(literal)))
        start += len(literal) + 1
    utterance = ' '.join(parts)
    tool = registry.get('subset_cells')
    spec = tool.optional_arguments['criteria']
    declaration = StructuredArgument('subset_cells', 'criteria', utterance, 0, len(utterance), tuple(members))
    criteria = admit_scientific_argument(declaration, utterance, spec)
    args = prepared(registry, source, criteria) | {'output_dir': str(tmp_path/'subset')}
    registry.validate_arguments(tool.name, args)
    result = cell_subsetting._execute(args, 'large-filter')
    mask = obs['path'].isin(labels[:10])
    if mode == 'out':
        mask = ~mask
    for index in range(1, 7):
        mask &= obs[f'qc{index}'].gt(index)
    assert_equal(ad.read_h5ad(result['matrix_path']), ad.read_h5ad(source)[mask, :].copy())
    assert len(result['parameters']['filters']) == 7
    assert len(result['parameters']['filters'][0]['values']) == 10


def test_structured_parameters_use_the_registered_key_pattern(registry):
    from agent.application.structured_parameters import declarations
    from agent.application.turn_decisions import ArgumentMember, IntentError, StructuredArgument, admit_scientific_argument
    from agent.orchestration.registry import ToolArgumentError

    tool = registry.get('subset_cells')
    spec = tool.optional_arguments['criteria']
    criteria = {'field_20': 'sample', **{f'in_20_{index}': f'A{index}' for index in range(1, 41)}}
    declared, = declarations([dict(tool=tool.name, argument='criteria', value=criteria)], registry)
    assert dict(declared.value) == criteria
    for invalid in ('field_0', 'in_1_0', 'ne_1_1', 'category_1_1'):
        with pytest.raises(ToolArgumentError, match='unregistered structured member'):
            spec.validate('criteria', {invalid: 'A'})
        item = ArgumentMember(invalid, 'string', 'A', 0, 1)
        declaration = StructuredArgument(tool.name, 'criteria', 'A', 0, 1, (item,))
        with pytest.raises(IntentError, match='invalid_parameter_value'):
            admit_scientific_argument(declaration, 'A', spec)


def test_live_interpreter_schema_offers_numbered_subset_members(registry):
    from agent.application.turn_decisions import decision_schema
    from test_interpretation_protocol import accepts, context, execute

    utterance = 'For sample, retain G10 and require QC greater than 2.'
    members = [
        dict(name='field_1', kind='string', literal='sample', evidence='For sample'),
        dict(name='in_1_10', kind='string', literal='G10', evidence='retain G10'),
        dict(name='field_7', kind='string', literal='QC', evidence='require QC'),
        dict(name='gt_7', kind='number', literal='2', evidence='greater than 2'),
    ]
    proposal = dict(kind='set_arguments', task_id='task', step_id='subset',
                    arguments=[dict(tool='subset_cells', argument='criteria', native_function=None, members=members)])
    public = context(registry)
    public['dialogue']['current_task'] = dict(task_id='task', operations=[
        dict(step_id='subset', tool_name='subset_cells', status='pending')])
    schema = decision_schema(public, utterance=utterance)
    response = dict(turn_schema_version=1, decision=proposal)
    assert accepts(schema, response)
    members[1]['name'] = 'in_1_0'
    from test_interpretation_protocol import interpret_value
    from agent.application.turn_decisions import IntentError
    with pytest.raises(IntentError):
        decision = interpret_value(proposal, utterance, public)
        literal_values(registry, utterance, {}, decision.arguments)


@pytest.mark.parametrize('utterance, directive, field, mode, rows', [
    ('去除基因扰动标签缺失的细胞，只保留有基因扰动标签的细胞。', '只保留有基因扰动标签的细胞', None, 'notna', [0, 1, 2, 4, 5]),
    ('Retain cells missing sample.', 'missing', 'sample', 'isna', [3]),
    ('Keep nonmissing depth.', 'nonmissing', 'depth', 'notna', [0, 1, 2, 3, 5]),
])
def test_missingness_interpreter_contract(registry, source, utterance, directive, field, mode, rows):
    from agent.application.turn_decisions import decision_schema
    from test_interpretation_protocol import accepts, context, execute, interpret_value

    members = [dict(name=mode + '_1', kind='string', literal=directive, evidence=utterance)]
    if field:
        members.append(dict(name='field_1', kind='string', literal=field, evidence=utterance))
    proposal = dict(kind='set_arguments', task_id='task', step_id='subset',
                    arguments=[dict(tool='subset_cells', argument='criteria', native_function=None, members=members)])
    public = context(registry)
    public['dialogue']['current_task'] = dict(task_id='task', operations=[
        dict(step_id='subset', tool_name='subset_cells', status='pending')])
    assert accepts(decision_schema(public, utterance=utterance), dict(turn_schema_version=1, decision=proposal))
    decision = interpret_value(proposal, utterance, public)
    criteria, = literal_values(registry, utterance, {}, decision.arguments).values()
    if not field:
        with pytest.raises(ScientificInputRequired) as missing:
            prepared(registry, source, criteria)
        question, = missing.value.requirements
        assert question.member == 'field_1' and 'sample' in question.choices
    args = prepared(registry, source, criteria, {} if field else {'field_1': 'sample'})
    assert args['filters'] == [dict(field=field or 'sample', mode=mode)]
    assert cell_subsetting.positions(ad.read_h5ad(source).obs, args['filters']) == rows


def test_missingness_is_independent_of_category_spelling(tmp_path, registry):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic

    obs = pd.DataFrame({'x': pd.Categorical(['NA', None, 'Unknown', 'control', '', 'NaN'])},
                       index=list('zaybxc'))
    path = tmp_path / 'labels.h5ad'
    ad.AnnData(obs=obs).write_h5ad(path)
    args = prepared(registry, path, {'field_1': 'x', 'notna_1': True})
    result = cell_subsetting._execute(dict(args, output_dir=str(tmp_path / 'output')), 'labels')
    assert result['parameters']['filters'] == [dict(field='x', mode='notna')]
    assert result['source_identity']['sha256'] == args['input_sha256']
    assert ad.read_h5ad(result['matrix_path']).obs.x.tolist() == ['NA', 'Unknown', 'control', '', 'NaN']
    for invalid in (False, '', 1):
        with pytest.raises(ScientificDiagnostic):
            prepared(registry, path, {'field_1': 'x', 'notna_1': invalid})
    with pytest.raises(ValueError, match='no category'):
        cell_subsetting.positions(obs, [dict(field='x', mode='isna', values=['NA'])])
