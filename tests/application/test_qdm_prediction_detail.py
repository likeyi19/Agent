"""Read-only QDM detail through the accepted publication and Session evidence owners."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import pandas as pd
import pytest

from agent.application import scientific_dialogue as dialogue
from agent.application.dialogue_evidence import DetailRequest
from agent.application.turn_decisions import validate_scientific_detail
from agent.tools.analysis.cell_representation import OWNERS, QDM
from agent.tools.analysis.sequence_prediction import write
from test_dialogue_evidence import accepted, app


def publication(root, left, right, observed, ids, *, truth='cell_type'):
    owner = OWNERS[QDM].publication
    root.mkdir()
    frame = pd.DataFrame({'predicted_label_L2_k20': left, 'predicted_label_cosine_k20': right},
                         index=ids)
    if truth:
        frame['cell_type'] = pd.Categorical(observed)
    ad.AnnData(obs=frame).write_h5ad(root / 'query.h5ad')
    pins = []
    provenance = dict(k=20, transfer_status='performed', query_truth_label=truth, n_query=len(ids),
                      visualization=dict(method='Scanpy joint UMAP'))
    if truth is None:
        del provenance['query_truth_label']
    manifest = dict(arguments=dict(output_dir=str(root)), profile=owner.profile, provenance=provenance)
    for name in owner.files(manifest):
        path = root / name
        if not path.exists():
            path.write_bytes(b'fixture')
        pins.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         size_bytes=path.stat().st_size))
    manifest.update(files=pins,
        native_completion='succeeded', contract=owner.contract, result=dict(status='success',
            method='epiagent', species='human', runtime_seconds=0.0, n_cells=len(ids)))
    path = root / 'manifest.json'
    return owner.result(manifest, str(path), write(path, manifest))


def test_scientific_claim_uses_exact_accepted_query_and_single_generation(app, tmp_path):
    ids = ['cell-' + str(i) for i in range(63)] + ['GTAGGAGCAGGAGCAT']
    left = ['Oligodendrocyte'] * len(ids)
    right = left[:-1] + ['Excitatory neuron']
    result = publication(tmp_path / 'published', left, right, left, ids)
    revision, _, _ = accepted(app, QDM, overrides=result)
    target = dict(revision_id=revision, output_name='output0', subject=None,
                  accepted_step_sha256=app.sessions.load('session').revisions[-1].outputs[0].accepted_step_sha256)
    admitted = dict(intent='scientific', target=target, comparison=None)
    _, summary = dialogue.context(app.sessions, 'session', admitted)
    assert all(c.field != 'detail.qdm_predictions' for c in summary)
    detail = dict(section='qdm_predictions', subject=None, offset=0, limit=8)
    public, claims = dialogue.context(app.sessions, 'session', dict(admitted, detail=detail))
    claim, = (c for c in claims if c.field == 'detail.qdm_predictions')
    assert public['scope'] == 'accepted_summary_and_on_demand_facts'
    assert 'Detailed sidecars and raw artifacts are not read.' not in public['evidence_qualifications']
    assert claim.source['revision_id'] == revision
    assert claim.source['output_locator']['accepted_step_sha256'] == target['accepted_step_sha256']
    assert claim.source['artifact_sha256'] == result['analysis_sha256']
    calls = []

    def complete(*, prompt, response_schema):
        calls.append(json.loads(prompt))
        fact, = (c for c in calls[-1]['evidence']['claims'] if c['field'] == claim.field)
        value = fact['value']
        assert (value['n_query'], value['n_matching'], value['n_differing']) == (64, 63, 1)
        assert value['records'] == [dict(query_cell_id=ids[-1], observed_query_label='Oligodendrocyte',
            predicted_label_L2='Oligodendrocyte', predicted_label_cosine='Excitatory neuron',
            l2_matches_observed_label=True, cosine_matches_observed_label=False)]
        assert value['columns'] == dict(observed_query_label='cell_type',
            predicted_label_L2='predicted_label_L2_k20', predicted_label_cosine='predicted_label_cosine_k20')
        return json.dumps(dict(support='supported', paragraphs=[dict(kind='finding',
            text='L2 matches the original query annotation.', citations=[fact['claim_id']], comparisons=[])]))

    response = dialogue.generate(SimpleNamespace(complete=complete), 'Which predictions differ?',
                                 'question', public, claims)
    assert len(calls) == 1 and response.claims == (claim,)
    instructions = ' '.join(calls[0]['instructions'])
    assert 'Distinguish observations, predictions' in instructions
    assert 'significance, equivalence, superiority' not in instructions

    app.sessions.create('other')
    request = DetailRequest(**detail)
    assert app.sessions.evidence('other', revision, 'output0', detail=request).status == 'unavailable'
    with Path(result['analysis_path']).open('ab') as stream:
        stream.write(b'changed')
    stale = app.sessions.evidence('session', revision, 'output0', detail=request)
    assert stale.status == 'unavailable' and not stale.detail


@pytest.mark.parametrize('truth', ['cell_type', ''])
def test_partial_truth_and_ordered_selection(app, tmp_path, truth):
    ids = ['z', 'b', 'a', 'q']
    result = publication(tmp_path / 'published', ['A', 'A', 'B', 'B'], ['B', 'A', 'A', 'A'],
                         ['B', 'A', None, ' '], ids, truth=truth)
    rev, _, _ = accepted(app, QDM, overrides=result)

    def read(**kwargs):
        view = app.sessions.evidence('session', rev, 'output0', fields=(),
                                     detail=DetailRequest('qdm_predictions', **kwargs))
        fact, = view.detail
        return fact.to_dict()['value']

    value = read(limit=2)
    assert value['n_matching'] == 1 and value['n_differing'] == 3 and value['omitted_records'] == 1
    first, second = value['records']
    assert [first['query_cell_id'], second['query_cell_id']] == ['z', 'a']
    assert (first['predicted_label_L2'], first['predicted_label_cosine']) == ('A', 'B')
    assert first['observed_query_label'] == ('B' if truth else None)
    assert first['l2_matches_observed_label'] is (False if truth else None)
    assert first['cosine_matches_observed_label'] is (True if truth else None)
    assert second['observed_query_label'] is second['l2_matches_observed_label'] is second['cosine_matches_observed_label'] is None
    assert read(offset=2)['records'][0]['query_cell_id'] == 'q'
    assert read(offset=2)['records'][0]['observed_query_label'] is None
    assert read(subject='b')['records'][0]['predicted_label_L2'] == 'A'
    assert read(subject='absent')['total_selected'] == 0


def test_generated_column_cannot_become_observed_label(app, tmp_path):
    result = publication(tmp_path / 'published', ['A'], ['B'], ['A'], ['x'], truth='predicted_label_L2_k20')
    rev, _, _ = accepted(app, QDM, overrides=result)
    detail = DetailRequest('qdm_predictions')
    view = app.sessions.evidence('session', rev, 'output0', detail=detail)
    assert view.status == 'unavailable' and not view.detail
    with pytest.raises(ValueError):
        validate_scientific_detail(dict(section=detail.section, subject=None, offset=0, limit=8), 'second')


def test_mapping_only_detail(app, tmp_path):
    result = publication(tmp_path / 'published', ['A'], ['B'], [], ['x'], truth=None)
    rev, _, _ = accepted(app, QDM, overrides=result)
    view = app.sessions.evidence('session', rev, 'output0', detail=DetailRequest('qdm_predictions'))
    fact, = view.detail
    value = fact.to_dict()['value']
    assert value['records'] == [dict(query_cell_id='x', predicted_label_L2='A', predicted_label_cosine='B')]
    assert 'observed_query_label' not in value['columns']
