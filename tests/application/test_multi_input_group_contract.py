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
def submission(group):
    return dict(registered_input=group.attribution(), execution_inputs=_serialize(group.execution_inputs))


def test_group_exposes_registrations_without_global_file_arguments(selection):
    from agent.application.local_resources import file_handle, group_sources
    owner, records, group = selection
    assert not group.execution_inputs and not hasattr(group,'roles')
    assert [m['resource_id'] for m in group.members]==[r.resource_id for r in records]
    assert [s['source'] for s in group_sources(group)]==[file_handle(m) for m in group.members]
    reversed_group=owner.compose_group([r.resource_id for r in reversed(records)])
    for m in group.members:
        assert reversed_group.member(file_handle(m))==m
    with pytest.raises(ResourceAdmissionError):
        group.member('source.0')
    with pytest.raises(TypeError):
        group.members[0]['source_path']='/changed'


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
    selected=owner.compose_group([records[0].resource_id,duplicate.resource_id])
    assert selected.members[0]['resource_id'] != selected.members[1]['resource_id']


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
def test_independent_group_preserves_source_specific_facts(selection, kind):
    owner, records, _ = selection
    raw = owner.register('raw-' + kind, records[0].source_path, input_type=kind, label='Raw input',
        attribution='Declared kind, with no independent scientific qualification.')
    group = owner.compose_group([raw.resource_id, records[1].resource_id])
    assert [(r['resource_id'], r['input_type']) for r in group.members] == [
        (raw.resource_id,kind),(records[1].resource_id,'h5ad')]
    assert not group.execution_inputs


def test_completed_fastq_library_can_be_offered_with_a_matrix(selection):
    from test_fastq_composition import register
    owner, records, _ = selection
    members = register(owner, Path(records[0].source_path).parent)
    collection = owner.register_fastq_collection('complete-library',
        [member.resource_id for member in members], label='Complete FASTQ library',
        attribution='Existing explicit source-specific library contract.')
    group = owner.compose_group([collection.resource_id, records[1].resource_id])
    assert [m['resource_id'] for m in group.members] == [
        *[m['resource_id'] for m in collection.members], records[1].resource_id]
    assert all(m['fastq_attribution'] == owner.load(m['resource_id']).fastq_member for m in group.members[:-1])
    assert owner.compose_native(collection.resource_id,{}).collection_sha256 == collection.collection_sha256
