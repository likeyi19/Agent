"""BAM-specific scientific declarations use the shared task machinery."""
from dataclasses import asdict, replace
from pathlib import Path
import pytest
import sys
sys.path.insert(0, str(Path(__file__).parents[1]))

@pytest.mark.parametrize('case', ['retry','foreign','forged','mutation'])
def test_bam_metadata_binding_retains_original_integrity(tmp_path, case):
    from agent.application.local_resources import LocalResourceAdmission, ResourceAdmissionError
    owner=LocalResourceAdmission(tmp_path/'workspace',approved_source_roots=(tmp_path,))
    path=tmp_path/'original.attachment';path.write_bytes(b'storage-only fixture')
    original=owner.register('source',path,input_type='bam',label='Source',attribution='Simulated',session_id='session')
    source=original
    if case=='forged': source=replace(source,source_sha256='0'*64)
    if case=='mutation': path.write_bytes(b'changed')
    def bind():
        group = owner.compose_group([source.resource_id], session_id='other' if case=='foreign' else 'session')
        member, = group.members
        owner.validate_members([dict(member, source_sha256=source.source_sha256)])
        return owner.load(member['resource_id'])
    if case!='retry':
        with pytest.raises(ResourceAdmissionError):bind()
        assert not owner._path(owner.registration_id('bam')).exists()
    else:
        before=path.stat()
        typed=bind();assert bind()==typed==original and owner.session_records('session')==(original,)
        assert typed.source_path==original.source_path and typed.source_sha256==original.source_sha256
        assert (before.st_ino,before.st_blocks)==(path.stat().st_ino,path.stat().st_blocks)
        assert all(p.suffix in ('.json','.lock') for p in owner._workspace.root.rglob('*') if p.is_file())
