"""Typed raw declarations retain exact membership and owner validation."""
from dataclasses import asdict, replace
from types import SimpleNamespace
import json

import pytest

from agent.application.raw_handoff import FastqDeclaration, FastqMember, declaration, merge
from agent.application.native_raw_handoff import requirements
from agent.application.turn_decisions import IntentError, parse_decision
from agent.application.local_resources import LocalResourceAdmission, ResourceAdmissionError
from agent.application.input_sets import ScientificInputSet
from agent.application.session_state import digest

LAYOUT = 'tenx-atac-r1-r2-r3.v1'


def test_long_namespace_is_preserved():
    name = 'n' * 513
    assert FastqDeclaration(namespace=name).namespace == name


def members(*roles):
    return tuple(FastqMember(f'source.{i}', role, '001', '001') for i, role in enumerate(roles))


@pytest.mark.parametrize('change', [dict(layout='unresolved'), dict(layout='unsupported-role-set'),
    dict(barcode_policy='already_corrected'), dict(assay='SCATAC'), dict(resource='/tmp/context.json'),
    dict(namespace='a/b'),
    dict(members=members('R1','R1'))])
def test_closed_declarations(change):
    with pytest.raises(ValueError):
        FastqDeclaration(**change)


@pytest.mark.parametrize('field,value', [('layout', 'tenx-atac-r1-i2-r2.v1'), ('namespace', 'other'),
    ('species', 'mouse')])
def test_captured_declarations_cannot_be_replaced(field, value):
    original = FastqDeclaration(layout=LAYOUT, namespace='sample', species='human', resource='resource.reference')
    with pytest.raises(ValueError, match='cannot be replaced'):
        merge(original, FastqDeclaration(**{field: value}))


def test_no_member_reassignment_or_duplicate_slot():
    original = FastqDeclaration(members=members('R1', 'R2'))
    for added in (FastqMember('source.0','R3','001','001'), FastqMember('source.2','R2','001','001')):
        with pytest.raises(ValueError):
            merge(original, FastqDeclaration(members=(added,)))


def test_owner_layout_completeness_and_forged_handle():
    binding = SimpleNamespace(members=({}, {}, {}))
    base = FastqDeclaration(layout=LAYOUT, namespace='sample', members=members('R1','R2'))
    missing, _ = requirements(binding, base, (), {})
    assert any('R3 (genomic-read-2)' in item for item in missing)
    missing, _ = requirements(binding, replace(base, layout=None), (), {})
    assert not any('R3' in item for item in missing)
    with pytest.raises(ResourceAdmissionError):
        requirements(binding, replace(base, members=members('R1','I2')), (), {})
    with pytest.raises(ValueError, match='outside captured'):
        requirements(binding, replace(base, members=(FastqMember('source.15','R3','001','001'),)), (), {})


def test_wire_remains_closed_and_non_executable():
    value = dict(kind='request_roles', target='run_chromap', required_roles=[], roles=[],
        arguments=[], fastq=asdict(FastqDeclaration()))
    wire = lambda decision: json.dumps(dict(turn_schema_version=1, decision=decision))
    assert parse_decision(wire(value)).fastq == FastqDeclaration()
    for change in (dict(target='run_snapatac2'), dict(fastq=value['fastq'] | {'shell': 'run'}),
                   dict(required_roles=[dict(tool='run_chromap',port='intake')])):
        with pytest.raises(IntentError):
            parse_decision(wire(value | change))


def test_legacy_inputset_choice_and_catalog_identity_unchanged():
    from agent.application.resource_continuation import catalog
    choice = ScientificInputSet('legacy','Legacy',dict(species='human'),fastq_companion=True)
    from agent.schemas.orchestration import _serialize
    old = {k: _serialize(getattr(choice,k)) for k in choice.__dataclass_fields__ if k != 'fastq_whitelist'}
    assert choice.resource_choice()['definition_sha256'] == digest(old)
    assert catalog((choice,)) == [old]


def test_fastq_variant_does_not_admit_unrelated_epizoo_declarations():
    from agent.application.turn_decisions import RequestRoles, ScalarChoiceArgument
    from agent.application.dialogue_execution import _bind_arguments, _check_parameter_plan
    from agent.orchestration import build_default_tool_registry
    from agent.schemas import AgentPlan, PlanStep
    declaration=ScalarChoiceArgument('epizoo_embed_cells','species','human',0,5,'human')
    decision=RequestRoles('run_chromap', (), fastq=FastqDeclaration(),arguments=(declaration,))
    assert decision.fastq==FastqDeclaration() and decision.arguments==(declaration,)
    registry=build_default_tool_registry()
    values=_bind_arguments(registry,'human',{},decision.arguments)
    admitted=dict(inputs=values,arguments=[asdict(declaration)])
    with pytest.raises(IntentError):
        _check_parameter_plan(registry,AgentPlan('plan','request','Wrong downstream species.',(
            PlanStep('embed','epizoo_embed_cells',dict(species='mouse')),)),admitted,())



def source_binding_fixture(tmp_path):
    owner = LocalResourceAdmission(tmp_path/'workspace', approved_source_roots=(tmp_path,))
    path = tmp_path/'source.attachment'
    path.write_bytes(b'@read\nACGT\n+\nIIII\n')
    source = owner.register('source', path, input_type='attachment', label='opaque',
        attribution='simulated', session_id='session')
    declared = dict(library_id='library', fastq_layout=LAYOUT, role='R1', lane='001', chunk='001')
    def bind(**changes):
        return owner.bind_raw_source('bound', source, input_type='fastq', declaration=declared | changes, session_id='session')
    return owner, path, source, bind


def test_roles_bind_original_bytes_without_source_materialization(tmp_path):
    owner, path, source, bind = source_binding_fixture(tmp_path)
    original = path.read_bytes(); inode = path.stat().st_ino; blocks = path.stat().st_blocks
    bound = bind()
    assert bound.source_path == source.source_path == str(path)
    assert bound.source_sha256 == source.source_sha256 and bound.session_id == source.session_id
    assert source.resource_id in bound.attribution and source.record_sha256 in bound.attribution
    assert owner.load(source.resource_id) == source and source.input_type == 'attachment'
    assert bind() == bound and path.stat().st_ino == inode and path.stat().st_blocks == blocks
    assert path.read_bytes() == original
    assert not list(owner._workspace.root.rglob('*.fastq*'))
    assert all(p.suffix in ('.json','.lock') for p in owner._workspace.root.rglob('*') if p.is_file())
    with pytest.raises(ResourceAdmissionError):
        bind(library_id='another')
    assert owner.load(bound.resource_id) == bound and path.read_bytes() == original


@pytest.mark.parametrize('case', ['foreign', 'forged', 'tampered'])
def test_original_binding_rejects_substitution(tmp_path, case):
    owner, path, source, bind = source_binding_fixture(tmp_path)
    declared = dict(library_id='library',fastq_layout=LAYOUT,role='R1',lane='001',chunk='001')
    if case == 'tampered':
        path.write_bytes(path.read_bytes().replace(b'ACGT', b'TGCA'))
    if case == 'forged':
        other = tmp_path/'other';other.write_bytes(path.read_bytes())
        source = replace(source, source_path=str(other))
    with pytest.raises(ResourceAdmissionError):
        owner.bind_raw_source('bad',source,input_type='fastq', declaration=declared,
            session_id='other' if case == 'foreign' else 'session')
    assert not owner._path(owner.registration_id('bad')).exists()


def test_failed_metadata_publication_leaves_original_intact_and_can_retry(tmp_path, monkeypatch):
    import os
    owner,path,source,bind = source_binding_fixture(tmp_path)
    data=path.read_bytes();link=os.link
    def interrupted(*args,**kwargs):
        raise OSError('simulated publication interruption')
    monkeypatch.setattr(os,'link',interrupted)
    with pytest.raises(ResourceAdmissionError):
        bind()
    assert path.read_bytes()==data and owner.load(source.resource_id)==source
    assert not owner._path(owner.registration_id('bound')).exists()
    assert not list(owner._workspace.root.rglob('*.tmp'))
    monkeypatch.setattr(os,'link',link)
    assert bind().source_path==str(path)


@pytest.mark.parametrize('layout,roles', [(LAYOUT, ('R1','R2','R3')),
    ('tenx-atac-r1-i2-r2.v1', ('R1','I2','R2'))])
@pytest.mark.parametrize('compressed', [False, True])
def test_original_sources_reach_owner_with_exact_bytes_for_both_layouts(tmp_path, layout, roles, compressed):
    import gzip
    from pathlib import Path
    from agent.orchestration.registry import build_default_tool_registry
    owner = LocalResourceAdmission(tmp_path/'workspace', approved_source_roots=(tmp_path,),
        registry=build_default_tool_registry())
    records = []
    for role in roles:
        plain = b'@read\nACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIII\n'
        data = gzip.compress(plain, mtime=0) if compressed else plain
        path = tmp_path/(role+'.attachment'); path.write_bytes(data)
        source = owner.register(role, path, input_type='attachment', label='opaque', attribution='simulated', session_id='session')
        record = owner.bind_raw_source('typed-'+role, source, input_type='fastq',
            declaration=dict(library_id='library', fastq_layout=layout, role=role, lane='001', chunk='001'), session_id='session')
        assert record.fastq_member['role'] == role and record.fastq_member['fastq_layout'] == layout
        assert record.source_path == str(path) and path.read_bytes() == data
        assert owner.load(source.resource_id) == source
        records.append(record)
    collection=owner.register_fastq_collection('declared',[r.resource_id for r in records],label='Library',attribution='Synthetic')
    binding=owner.compose_native(collection.resource_id,{})
    assert binding.execution_inputs['read1_path']==(records[0].source_path,)
    assert binding.execution_inputs['read2_path']==(next(r.source_path for r in records if r.fastq_member['role']==('R3' if layout==LAYOUT else 'R2')),)
    owner.validate_binding(binding)


def test_native_source_roles_are_explicit_and_never_inferred_from_filenames(tmp_path):
    owner=LocalResourceAdmission(tmp_path/'workspace',approved_source_roots=(tmp_path,))
    records=[]
    for filename_role,declared_role in [('R1','R3'),('R2','R2'),('R3','R1')]:
        path=tmp_path/f'Library_S1_L001_{filename_role}_001.fastq';path.write_bytes(b'@read\nACGT\n+\nIIII\n')
        records.append(owner.register(filename_role,path,input_type='fastq',label=filename_role,attribution='Explicit role fixture',
            fastq_member=dict(library_id='library',fastq_layout=LAYOUT,role=declared_role,lane='001',chunk='001',compression='plain')))
    collection=owner.register_fastq_collection('explicit',[r.resource_id for r in records],label='Library',attribution='Synthetic')
    bound=owner.compose_native(collection.resource_id,{})
    assert bound.execution_inputs['read1_path']==(records[2].source_path,)
    assert bound.execution_inputs['read2_path']==(records[0].source_path,)
