"""A selected object must travel from the public offer to the actual call."""
import json
import os

from pathlib import Path
import random

import pytest

from fastapi.testclient import TestClient

from agent.application.uploads import H5ADUploadAdmission
from agent.tools.data.scatac_reference import species_identity
from agent.web.app import create_app
from test_direct_task import Script, file_input, operand, operation, product
from test_resource_decisions import backend
from test_preparation_source_contracts import wait


@pytest.fixture(autouse=True)
def tiny_index_budget(monkeypatch):
    for key, value in [('AGENT_NATIVE_MEMORY_BYTES', str(4 * 1024**3)), ('AGENT_NATIVE_CPU_COUNT', '1')]:
        if key not in os.environ:
            monkeypatch.setenv(key, value)


def genome(root):
    sequence = ''.join(random.Random(42).choices('ACGT', k=4096))
    fasta = root / 'opaque'
    fasta.write_text('>chr1\n' + sequence + '\n')
    fai = root / 'companion'
    fai.write_text('chr1\t4096\t6\t4096\t4097\n')
    return fasta, fai


def indexing(*inputs):
    return dict(kind='plan', steps=[operation('build', 'run_chromap',
        operand('function_name', 'registered_choice', choice='index'), *inputs)],
        products=[product('build', 'index')])


def test_library_genome_invoked_by_discovered_identity(tmp_path):
    model = Script()
    model.target = 'run_chromap'
    app = backend(tmp_path, model)
    app.create_session('session')
    fasta, fai = genome(tmp_path)
    entry = app.resources.library.install_genome(fasta, fai, species=species_identity('human'), assembly='fixture',
        label='Synthetic reference', version='1', provenance='Synthetic', usage='Test')
    def proposal():
        row, = model.calls[-1]['research_context']['task']['shared_resources']
        assert row == model.calls[0]['dialogue']['shared_resources'][0]
        assert set(row['components']) == {'reference', 'chrom_sizes'}
        return indexing(file_input(row['id'], 'reference'))
    model.proposal = proposal
    view = app.submit_turn('session', 'index', 'Build the index of the synthetic reference.', expected_generation=0)
    assert view.status == 'succeeded', view.to_dict()
    state = app._application.sessions.load('session')
    op, = state.current_task['operations']
    assert op['sources'][1]['input_name'] == entry['id']
    binding, = state.interactions[-1].admitted['native_resource_bindings']
    assert binding['resource'] == entry['id'] and binding['port'] == 'reference'
    step, = app._application.run_store.load(view.run_id).steps
    assert step.resolved_arguments['reference_path'] == str(fasta)
    assert step.resolved_arguments['reference_sha256'] == entry['resource']['genome']['fasta']['sha256']
    assert Path(step.result['index_path']).stat().st_size > 0
    assert str(tmp_path) not in json.dumps(model.calls)


def test_http_typed_selection_and_reference_upload(tmp_path):
    model = Script()
    model.target = 'run_chromap'
    app = backend(tmp_path, model)
    app.create_session('session')
    fasta, _ = genome(tmp_path)
    root = app._application.workspace_root / 'uploads'
    root.mkdir()
    uploads = H5ADUploadAdmission(app.resources, root)
    def proposal():
        rows = model.calls[-1]['research_context']['task']['selected_sources']
        assert [r['input_type'] for r in rows] == ['bam', 'fastq', 'external_fragments', 'attachment']
        return indexing()
    model.proposal = proposal
    ids = []
    for kind, data in [('bam', b'BAM\1'),
                       ('external_fragments', b'chr1\t1\t5\tA\t1\n')]:
        path = tmp_path / kind
        path.write_bytes(data)
        ids.append(app.resources.register(kind, path, input_type=kind, label='Input',
            attribution='typed test', session_id='session').resource_id)
    with TestClient(create_app(app, uploads=uploads)) as client:
        url = '/api/v1/sessions/session'
        def upload(key, data, kind):
            response = client.put(url + '/uploads/' + key, content=data, headers={'Content-Type':'application/octet-stream'},
                                  params=dict(filename='unidentified', input_type=kind))
            assert response.status_code == 201, response.text
            return response.json()['resource_id']
        def post(key, **kwargs):
            response = client.post(url+'/turns', json=dict(turn_id=key, expected_generation=0, **kwargs))
            assert response.status_code == 202, response.text
            return wait(client, key)
        ids.insert(1, upload('typed', b'@x\nACGT\n+\nIIII\n', 'fastq'))
        raw = upload('reads', b'@read\nACGT\n+\nIIII\n', 'attachment')
        question = post('start', utterance='Build a genome index.', resource_ids=ids, attachment_ids=[raw])
        assert question['status'] == 'clarification', question
        action, = question['clarification_choices']
        assert (action['action'], action['step_id'], action['argument']) == ('upload_source', 'build', 'reference_path')
        added = upload('genome', fasta.read_bytes(), 'fasta')
        updated = post('supply', resume_task_id=question['preparation_task_id'], attachment_ids=[added])
        selection, = (c for c in updated['clarification_choices'] if c.get('choice_identity'))
        assert selection['choice_identity'] == 'source.' + added
        done = post('select', clarification_choice=dict(question_turn_id='supply', handle=selection['handle']))
        assert done['status'] == 'succeeded', done
        state = app._application.sessions.load('session')
        op, = state.current_task['operations']
        assert op['sources'][-1]['input_name'] == selection['choice_identity']
        step, = app._application.run_store.load(done['run_id']).steps
        assert step.resolved_arguments['reference_path'] == app.resources.load(added).source_path
        assert Path(step.result['index_path']).stat().st_size > 0
        assert sum('turn_schema_version' in c for c in model.calls) == 1
        assert sum('semantic_prompt_version' in c for c in model.calls) == 1


def test_fragment_import_uses_paired_fai_and_explicit_fragment_object(tmp_path, monkeypatch):
    from agent.schemas import VerificationCheck, VerificationResult
    from test_preparation_owner_contracts import setup
    model = Script()
    model.target = 'run_snapatac2'
    app, executor = setup(tmp_path, model)
    fasta, fai = genome(tmp_path)
    fragments = tmp_path / 'opaque2'
    fragments.write_text('chr1\t5\t30\tcell1\t1\n')
    ref = app.resources.register('reference', fasta, source_index_path=fai, input_type='fasta',
        session_id='session', label='Reference', attribution='test')
    reads = app.resources.register('fragments', fragments, input_type='external_fragments',
        session_id='session', label='Fragments', attribution='test')
    def proposal():
        selected = model.calls[-1]['research_context']['task']['selected_sources']
        reference, source = selected
        assert reference['has_source_index'] and 'chrom_sizes' in reference['components']
        assert source['input_type'] == 'external_fragments'
        return dict(kind='plan',steps=[operation('import','run_snapatac2',
            operand('function_name','registered_choice',choice='pp.import_fragments'),
            file_input(source['source']),file_input(reference['source'],'chrom_sizes'))],
            products=[product('import')])
    model.proposal = proposal
    captured = []
    def preflight(plan):
        captured.append(plan)
        return VerificationResult(False,'plan',plan.plan_id,(VerificationCheck('withheld',False,'Fixture'),))
    monkeypatch.setattr(executor, 'preflight', preflight)
    view = app.submit_turn('session','import','Import fragments with the supplied chromosome sizes.',
        expected_generation=0, registered_input=app.resources.compose_group([ref.resource_id,reads.resource_id]))
    assert view.error and view.error.code == 'PLAN_PREFLIGHT_FAILED', view.to_dict()
    step, = captured[0].steps
    assert step.arguments['input_path'] == str(fragments)
    assert step.arguments['chrom_sizes_path'] == str(fai)
    assert step.arguments['chrom_sizes_sha256'] == ref.source_index['sha256']
    assert str(tmp_path) not in json.dumps(model.calls)
