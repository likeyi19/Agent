"""Closed registered membership and compiled consumer admission, without science."""
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures('isolated_binding_catalog')


from agent.application.local_resources import (
    LocalResourceAdmission, RegisteredInputGroup, ResourceAdmissionError,
)
from agent.schemas.orchestration import _serialize, StepOutputRef


@pytest.fixture
def selection(tmp_path):
    sources = tmp_path / 'sources'
    sources.mkdir()
    owner = LocalResourceAdmission(tmp_path / 'workspace', approved_source_roots=(sources,))
    records = []
    for index in range(2):
        source = sources / f'source-{index}.h5ad'
        source.write_bytes(f'Byte registration without scientific qualification {index}'.encode())
        records.append(owner.register(f'selected-{index}', source, label=f'Selected {index + 1}',
            attribution='Explicit independent synthetic source, not scientific proof.'))
    group = owner.compose_group([record.resource_id for record in records])
    return owner, records, group


def roles():
    return [dict(tool='cluster_cells', port='analysis', source='source.0'),
        dict(tool='evaluate_cell_clustering', port='ground_truth_dataset', source='source.1')]


def submission(group):
    return dict(registered_input=group.attribution(), execution_inputs=_serialize(group.execution_inputs))


def plan(group):
    values = _serialize(group.execution_inputs)
    return SimpleNamespace(steps=(
        SimpleNamespace(tool_name='cluster_cells', arguments=dict(analysis_path=values['analysis_path'])),
        SimpleNamespace(tool_name='evaluate_cell_clustering', arguments=dict(
            analysis_path=StepOutputRef('cluster', 'analysis_path'),
            reference_h5ad_path=values['reference_h5ad_path'])),
    ))


def test_order_membership_projection_and_aliases_have_distinct_ownership(selection):
    owner, records, group = selection
    assert not group.roles and not group.execution_inputs
    assert [member['resource_id'] for member in group.members] == [record.resource_id for record in records]
    projected = owner.group_choices(group)
    text = json.dumps(projected)
    for record in records:
        for private in (record.resource_id, record.record_sha256, record.source_sha256, record.source_path):
            assert private not in text
    assert [source['position'] for source in projected['sources']] == [1, 2]
    bound = owner.bind_group(group, roles())
    assert _serialize(bound.execution_inputs) == dict(analysis_path=records[0].source_path,
        reference_h5ad_path=records[1].source_path)
    owner.validate_plan(submission(bound), plan(bound))
    with pytest.raises(FrozenInstanceError):
        bound.members = ()
    with pytest.raises(TypeError):
        bound.members[0]['source_path'] = '/changed'


@pytest.mark.parametrize('alias', ['input_path', 'analysis_path', 'reference_h5ad_path',
                                  'reference_input_path', 'query_input_path', 'output_dir'])
def test_companion_path_cannot_masquerade_as_registered_selection(selection, alias):
    owner, records, _ = selection
    with pytest.raises(ResourceAdmissionError):
        owner.compose_group([record.resource_id for record in records], {alias: records[0].source_path})


def test_distinct_registrations_of_same_locator_cannot_collapse_roles(selection):
    owner, records, _ = selection
    duplicate = owner.register('second-registration', records[0].source_path, label='Another name',
        attribution='Duplicate locator is not an independent selected source.')
    with pytest.raises(ResourceAdmissionError):
        owner.compose_group([records[0].resource_id, duplicate.resource_id])


def test_unassigned_selected_source_and_conflicting_shared_alias_fail_closed(selection):
    owner, _, group = selection
    with pytest.raises(ResourceAdmissionError):
        owner.bind_group(group, roles()[:1])
    with pytest.raises(ResourceAdmissionError):
        owner.bind_group(group, [roles()[0],
            dict(tool='evaluate_cell_clustering', port='analysis', source='source.1')])


@pytest.mark.parametrize('field,value', [('source_path', '/forged/source.h5ad'),
    ('record_sha256', 'f' * 64), ('label', 'Changed identity')])
def test_captured_fields_require_exact_registration_not_path_allowance(selection, field, value):
    owner, _, group = selection
    members = _serialize(group.members)
    members[0][field] = value
    forged = replace(group, members=members)
    with pytest.raises(ResourceAdmissionError):
        owner.validate_binding(forged, verify_source=False)


@pytest.mark.parametrize('kind', ['bam', 'external_fragments', 'fastq'])
def test_independent_group_does_not_replace_source_specific_contract(selection, kind):
    owner, records, _ = selection
    raw = owner.register('raw-' + kind, records[0].source_path, input_type=kind, label='Raw input',
        attribution='Declared kind, with no independent scientific qualification.')
    with pytest.raises(ResourceAdmissionError):
        owner.compose_group([raw.resource_id, records[1].resource_id])


@pytest.mark.parametrize('variant', ['unused', 'substitute', 'foreign_consumer', 'literal'])
def test_exact_authorized_compiled_consumers_are_required(selection, variant):
    owner, records, group = selection
    bound = owner.bind_group(group, roles())
    compiled = plan(bound)
    first, second = compiled.steps
    if variant == 'unused':
        compiled.steps = (first,)
    elif variant == 'substitute':
        first.arguments['analysis_path'] = records[1].source_path
    elif variant == 'foreign_consumer':
        compiled.steps += (SimpleNamespace(tool_name='mock_embed_cells',
            arguments=dict(input_path=records[1].source_path)),)
    elif variant == 'literal':
        second.arguments['analysis_path'] = '/unregistered/clustered.h5ad'
    with pytest.raises(ResourceAdmissionError):
        owner.validate_plan(submission(bound), compiled)


def test_unbound_selection_cannot_authorize_a_plan(selection):
    owner, _, group = selection
    with pytest.raises(ResourceAdmissionError):
        owner.validate_plan(submission(group), SimpleNamespace(steps=()))


def test_selected_dataset_may_flow_through_exact_inspection_output(selection):
    from agent.orchestration import PlanStep
    owner, records, _ = selection
    group = owner.compose_group([records[0].resource_id])
    bound = owner.bind_group(group, [dict(tool='mock_embed_cells', port='dataset', source='source.0')])
    inspection = PlanStep('inspect', 'inspect_scATAC', dict(path=records[0].source_path))
    pca = PlanStep('pca', 'mock_embed_cells',
                  dict(input_path=StepOutputRef('inspect', 'input_path')), depends_on=('inspect',))
    owner.validate_plan(submission(bound), SimpleNamespace(steps=(inspection, pca)))
    resolved = [SimpleNamespace(tool_name='inspect_scATAC',
                               resolved_arguments=dict(path=records[0].source_path)),
                SimpleNamespace(tool_name='mock_embed_cells',
                                resolved_arguments=dict(input_path=records[0].source_path))]
    owner.validate_result(submission(bound), resolved)
    for wrong in (StepOutputRef('inspect', 'n_cells'), StepOutputRef('unknown', 'input_path')):
        bad = PlanStep('pca', 'mock_embed_cells', dict(input_path=wrong))
        with pytest.raises(ResourceAdmissionError):
            owner.validate_plan(submission(bound), SimpleNamespace(steps=(inspection, bad)))
    other = PlanStep('inspect', 'inspect_scATAC', dict(path=records[1].source_path))
    with pytest.raises(ResourceAdmissionError):
        owner.validate_plan(submission(bound), SimpleNamespace(steps=(other, pca)))


def test_first_acceptance_uses_inspection_source_from_execution_unit_entry(selection):
    from agent.schemas import AgentPlan, PlanStep

    owner, records, _ = selection
    source = records[0].source_path
    group = owner.compose_group([records[0].resource_id])
    bound = owner.bind_group(group, [dict(tool='inspect_scATAC', port='dataset', source='source.0')])
    inspection = PlanStep('inspect', 'inspect_scATAC', dict(path=source))
    entry = PlanStep('entry', 'mock_embed_cells',
                     dict(input_path=StepOutputRef('inspect', 'input_path')), ('inspect',))
    terminal = PlanStep('terminal', 'mock_embed_cells',
                        dict(input_path=StepOutputRef('entry', 'matrix_path')), ('entry',))
    plan = AgentPlan('plan', 'request', 'Reuse the inspected source within one unit.', (inspection, entry, terminal))
    resolved = [
        SimpleNamespace(step_id='inspect', tool_name='inspect_scATAC', resolved_arguments=dict(path=source)),
        SimpleNamespace(step_id='entry', tool_name='mock_embed_cells', resolved_arguments={}),
        SimpleNamespace(step_id='terminal', tool_name='mock_embed_cells',
                        resolved_arguments=dict(input_path=source, continuous_operations=[dict(step_id='terminal')])),
    ]
    owner.validate_plan(submission(bound), plan)
    owner.validate_result(submission(bound), resolved, plan=plan)

    unbound_entry = replace(entry, arguments={'input_path': records[1].source_path}, depends_on=())
    changed = replace(plan, steps=(inspection, unbound_entry, terminal))
    with pytest.raises(ResourceAdmissionError, match='exact selected inputs'):
        owner.validate_result(submission(bound), resolved, plan=changed)


@pytest.mark.parametrize('inspection_output', [False, True])
@pytest.mark.parametrize('attachment_candidates', [False, True])
def test_one_exact_source_can_be_explicitly_bound_to_inspection_and_pca(
        selection, inspection_output, attachment_candidates):
    from agent.orchestration import PlanStep
    owner, records, _ = selection
    # Candidate selections may also contain an unrelated staged file.
    selected = records if attachment_candidates else records[:1]
    group = owner.compose_group([record.resource_id for record in selected],
                                attachment_candidates=attachment_candidates)
    declared = [dict(tool=tool, port='dataset', source='source.0')
                for tool in ('inspect_scATAC', 'mock_embed_cells')]
    bound = owner.bind_group(group, declared)
    assert _serialize(bound.roles) == declared
    assert _serialize(bound.execution_inputs) == {'input_path': records[0].source_path}
    assert _serialize(group.roles) == [] and _serialize(group.execution_inputs) == {}
    inspection = PlanStep('inspect', 'inspect_scATAC', dict(path=records[0].source_path))
    path = StepOutputRef('inspect', 'input_path') if inspection_output else records[0].source_path
    pca = PlanStep('pca', 'mock_embed_cells', dict(input_path=path),
                  depends_on=('inspect',) if inspection_output else ())
    owner.validate_plan(submission(bound), SimpleNamespace(steps=(inspection, pca)))
    resolved = [SimpleNamespace(tool_name='inspect_scATAC',
                               resolved_arguments=dict(path=records[0].source_path)),
                SimpleNamespace(tool_name='mock_embed_cells',
                                resolved_arguments=dict(input_path=records[0].source_path))]
    owner.validate_result(submission(bound), resolved)
    # Every explicitly authorized consumer still has to consume its exact input.
    with pytest.raises(ResourceAdmissionError) as rejected:
        owner.validate_plan(submission(bound), SimpleNamespace(steps=(pca,)))
    assert rejected.value.code == 'MULTI_INPUT_SOURCE_MISMATCH'


def test_plan_reuses_selected_source_only_for_compatible_direct_consumers(selection):
    from agent.orchestration import PlanStep
    owner, records, _ = selection
    group = owner.compose_group([record.resource_id for record in records], attachment_candidates=True)
    bound = owner.bind_group(group, [dict(tool='run_scanpy', port='dataset', source='source.0')])
    captured = submission(bound)
    original, unused = (record.source_path for record in records)
    first = PlanStep('filter', 'run_scanpy', dict(input_path=original))
    second = PlanStep('embedding', 'mock_embed_cells', dict(input_path=original))
    workflow = SimpleNamespace(steps=(first, second))
    effective = owner.validate_plan(captured, workflow)
    assert _serialize(effective.roles) == [
        dict(tool='mock_embed_cells', port='dataset', source='source.0'),
        dict(tool='run_scanpy', port='dataset', source='source.0'),
    ]
    assert _serialize(bound.roles) == captured['registered_input']['roles']
    assert effective.members == bound.members

    for other in (
        replace(second, arguments={'input_path': unused}),
        PlanStep('evaluate', 'evaluate_cell_clustering', dict(reference_h5ad_path=original)),
    ):
        with pytest.raises(ResourceAdmissionError) as rejected:
            owner.validate_plan(captured, SimpleNamespace(steps=(first, other)))
        assert rejected.value.code == 'MULTI_INPUT_SOURCE_MISMATCH'

    owner.validate_group_consumer(submission(effective), second, second.arguments)
    Path(original).write_bytes(b'Changed bytes after plan admission')
    with pytest.raises(ResourceAdmissionError):
        owner.validate_group_consumer(submission(effective), second, second.arguments)


@pytest.mark.parametrize('variant', ['different_sources', 'duplicate_consumer'])
def test_explicit_shared_source_does_not_allow_conflicting_alias_or_duplicate_consumer(selection, variant):
    owner, records, _ = selection
    declared = [dict(tool='inspect_scATAC', port='dataset', source='source.0'),
                dict(tool='mock_embed_cells', port='dataset', source='source.1')]
    if variant == 'duplicate_consumer':
        declared[1] = dict(declared[0])
    group = owner.compose_group([record.resource_id for record in records], attachment_candidates=True)
    with pytest.raises(ResourceAdmissionError) as rejected:
        owner.bind_group(group, declared)
    assert rejected.value.code == 'MULTI_INPUT_ROLE_INVALID'


def test_completed_fastq_library_is_rejected_as_independent_h5ad_group(selection):
    from test_fastq_composition import register
    owner, records, _ = selection
    members = register(owner, Path(records[0].source_path).parent)
    collection = owner.register_fastq_collection('complete-library',
        [member.resource_id for member in members], label='Complete FASTQ library',
        attribution='Existing explicit source-specific library contract.')
    with pytest.raises(ResourceAdmissionError):
        owner.compose_group([collection.resource_id, records[1].resource_id])
    assert owner.compose_native(collection.resource_id,{}).collection_sha256 == collection.collection_sha256
