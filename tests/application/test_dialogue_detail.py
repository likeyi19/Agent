"""Bounded publication access, not owner recomputation or biological qualification."""
import gzip
import hashlib
import json
from dataclasses import replace

import pytest

from agent.application.dialogue_evidence import DetailRequest
from agent.application import dialogue_evidence as de
from agent.application import scientific_dialogue as sd
from test_dialogue_evidence import app, accepted, forbid_work, files
from test_scientific_dialogue import Model, question, ask


def publication(app, *, qc=False, candidates=2, huge=False):
    root = app.workspace_root / 'published'
    root.mkdir(exist_ok=True)
    def write(name, value, raw=False):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        data = value if raw else json.dumps(value).encode()
        path.write_bytes(data)
        return dict(sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
    if qc:
        from agent.tools.data._barcode_qc_contract import CONTRACT, ARTIFACT
        from agent.tools.data.scatac_qc_profile import PROFILE_SHA256
        binding = write('lengths.tsv.gz', gzip.compress(''.join(f'{i}\t{i*2}\n' for i in range(1,1002)).encode()), True)
        manifest = dict(contract_version=CONTRACT, artifact_type=ARTIFACT, schema_version=1,
            science_profile_sha256=PROFILE_SHA256, histogram=dict(path='lengths.tsv.gz', **binding))
        tool = 'compute_scATAC_qc'
        values = {}
    else:
        from agent.tools.analysis.hierarchical_annotation import CONTRACT
        ARTIFACT = 'hierarchical_annotation'
        groups = [dict(branch_id=g, parent=None, level=1, cluster=g, annotation_round='initial', n_cells=3,
            annotation=dict(status='assigned', preferred=[dict(cell_name='B',species='Human')]),
            stopping_reason='maximum_levels') for g in ('3','7')]
        clusters = [dict(cluster=g, tests=[dict(candidate=dict(cell_name='B' if n==0 else f'C{n}',species='Human'),
            pvalue=.001,pvalue_adj=.01,significant=True,matched_genes=['MS4A1'] if not huge else ['X'*20000])
            for n in range(candidates)], markers=[dict(feature='MS4A1',positive=True,pvalue_adj=.01)]) for g in ('3','7')]
        pins = [dict(path=str(root/name),**write(name,value)) for name,value in (
            ('hierarchy.json',dict(branches=groups)),('annotations.json',dict(initial=dict(clusters=clusters))))]
        manifest = dict(contract_version=CONTRACT,files=pins,schema_version=1)
        tool = 'annotate_scATAC_cell_types'
        values = dict(branch_summary=[dict(branch_id=g['branch_id'],n_cells=3,label='B',status='assigned') for g in groups],branches_omitted=0)
    binding = write('manifest.json',manifest)
    rid = accepted(app, tool, overrides=dict(values, manifest_path=str(root/'manifest.json'),
        manifest_sha256=binding['sha256'], contract_version=CONTRACT, artifact_type=ARTIFACT, artifact_schema_version=manifest['schema_version']))[0]
    return rid, root


def test_annotation_exact_detail_and_no_work(app, monkeypatch):
    rid, root = publication(app)
    guarded = forbid_work(app, monkeypatch)
    before = files(app)
    view = guarded.sessions.evidence('session',rid,'output0', detail=DetailRequest('annotation_rationale','3',1))
    assert view.status == 'available', view
    facts = {f.field:f for f in view.detail}
    assert facts['assignment.0'].value['annotation']['status'] == 'assigned'
    assert facts['candidate.0'].value['matched_genes'] == ('MS4A1',)
    assert facts['candidate.records_omitted.0'].value == 1
    assert facts['marker.0'].value['feature'] == 'MS4A1'
    assert facts['candidate.0'].artifact_sha256 == hashlib.sha256((root/'annotations.json').read_bytes()).hexdigest()
    assert facts['candidate.0'].source_pointer == '/initial/clusters/0/tests/0'
    assert files(app) == before


@pytest.mark.parametrize('attack', ['missing','corrupt','manifest','subject','candidate','section','symlink'])
def test_detail_fails_closed(app, monkeypatch, attack):
    rid, root = publication(app)
    request = DetailRequest('annotation_rationale','3')
    path = root/'annotations.json'
    if attack == 'missing': path.unlink()
    if attack == 'corrupt': path.write_bytes(path.read_bytes()+b' ')
    if attack == 'manifest': (root/'manifest.json').write_text('{}')
    if attack == 'subject': request = replace(request, subject='99')
    if attack == 'candidate': request = replace(request, candidate='unknown')
    if attack == 'section': request = replace(request, section='arbitrary/path')
    if attack == 'symlink':
        target = root/'other.json'; path.rename(target); path.symlink_to(target)
    result = forbid_work(app,monkeypatch).sessions.evidence('session',rid,'output0',detail=request)
    assert result.status in ('unavailable','unsupported') and not result.detail and not result.facts


def test_large_requested_record_is_intact(app, monkeypatch):
    from agent.tools.analysis.hierarchical_annotation import publication as owner
    # The fixture contains only the two detail files. Stub the full publication
    # owner but verify the manifest pin here and both sidecar pins in _detail.
    def load(self, path, sha):
        payload = path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == sha
        return json.loads(payload), None
    monkeypatch.setattr(type(owner), 'load', load)
    rid, _ = publication(app, huge=True)
    view = app.sessions.evidence('session',rid,'output0',detail=DetailRequest('annotation_rationale','3'))
    assert view.status == 'available'
    fact = next(f for f in view.detail if f.field == 'candidate.0')
    assert fact.status == 'available' and fact.value['matched_genes'] == ('X'*20000,)


def test_non_annotation_histogram_shape(app, monkeypatch):
    rid, _ = publication(app,qc=True)
    view = forbid_work(app,monkeypatch).sessions.evidence('session',rid,'output0',detail=DetailRequest('length_histogram',limit=2))
    assert view.status=='available',view
    assert view.detail[0].value == {'length_bin':'1','fragment_records':2}
    assert view.detail[1].value == {'length_bin':'2','fragment_records':4}
    assert view.detail[-1].value==999


def test_detail_restart_subject_followup_and_comparison(app, monkeypatch):
    publication(app)
    app = forbid_work(app,monkeypatch)
    fields = ['detail.assignment.0','detail.candidate.0']
    first = ask(app,'a','Why was cluster 3 annotated this way?',Model(question(subject='3'),fields))
    assert first.status=='answered',first
    assert first.scientific.evidence_scope=='accepted_summary_and_published_detail'
    from agent.application import ResearchAgentApplication
    restarted = ResearchAgentApplication(app.workspace_root,registry=app.registry)
    second = ask(restarted,'b','What about cluster 7?',Model(question('@focus','7'),fields))
    assert second.status=='answered',second
    pair = ask(restarted,'c','How do their supporting markers differ?',Model(question('@focus',comparison=dict(output='@previous',subject=None)),fields))
    assert pair.status=='answered',pair
    assert {c.subject for c in pair.scientific.claims}=={'3','7'}
    assert all(c.source['artifact_sha256'] for c in pair.scientific.claims)
    limit = ask(restarted,'d','Does this prove distinct cell types?',Model(question('@focus'),fields,support='insufficient_evidence'))
    assert limit.scientific.support=='insufficient_evidence'


@pytest.mark.parametrize('change', ['qc_identity_sha256','selection_method','resource_qualification','selection_profile_sha256'])
def test_comparison_scope_and_semantic_mismatch(app, monkeypatch, change):
    values = dict(qc_identity_sha256='a'*64,n_selected=8)
    accepted(app,'select_scATAC_cells',arguments=dict(min_qc_fragment_records=1,min_tss_enrichment='4'),overrides=values,extra_facts={'selection_profile_sha256':'a'*64})
    other = dict(values)
    extra = {'selection_profile_sha256':'a'*64}
    if change in other or change != 'selection_profile_sha256': other[change]='different'
    else: extra[change]='b'*64
    accepted(app,'select_scATAC_cells',arguments=dict(min_qc_fragment_records=1,min_tss_enrichment='4'),name='second',overrides=other,extra_facts=extra)
    response = ask(forbid_work(app,monkeypatch),'a','Compare with the parent.',Model(question(comparison=dict(output='r1',subject=None)),['n_selected']))
    assert response.status=='answered'
    assert any('No compatible measurement pairs' in x for x in response.scientific.limitations)


def test_other_cross_result_comparison_requires_reviewed_scope(app):
    accepted(app,'inspect_scATAC')
    accepted(app,'inspect_scATAC',name='second')
    response=ask(app,'a','Compare with the parent.',Model(question(comparison=dict(output='r1',subject=None)),['n_cells']))
    assert response.status=='answered'
    assert any('No compatible measurement pairs' in x for x in response.scientific.limitations)


def test_invalid_detail_bound(app):
    assert DetailRequest('length_histogram',limit=513).limit == 513
    for limit in (0,-1,True):
        with pytest.raises(ValueError): DetailRequest('length_histogram',limit=limit)


def test_comparison_pair_is_agent_bound(app):
    values = dict(qc_identity_sha256='a'*64,n_selected=8)
    accepted(app,'select_scATAC_cells',arguments=dict(min_qc_fragment_records=1,min_tss_enrichment='4'),overrides=values)
    accepted(app,'select_scATAC_cells',arguments=dict(min_qc_fragment_records=1,min_tss_enrichment='4'),name='second',overrides=dict(values,n_selected=5))
    def reply(payload):
        evidence=payload['evidence']
        by_id={c['claim_id']:c for c in evidence['claims']}
        pair=next(p for p in evidence['comparison']['pairs'] if by_id[p['left']]['field']=='n_selected')
        assert pair['relationship']=='different'
        assert evidence['comparison']['ranking_available'] is False
        return dict(support='supported',paragraphs=[dict(text='The accepted detail operands are different.', kind='finding', citations=[pair['left'],pair['right']], comparisons=[pair['id']])])
    response=ask(app,'a','Compare selected counts with the parent.',Model(question(comparison=dict(output='r1',subject=None)),response=reply))
    assert response.status=='answered',response
    assert {c.value for c in response.scientific.claims}=={5,8}
    assert 'different' in response.text


def test_no_file_discovery_and_exact_candidate_selection(app,monkeypatch):
    rid,_=publication(app,candidates=4)
    from pathlib import Path
    def forbidden(*args,**kwargs): raise AssertionError('arbitrary discovery')
    monkeypatch.setattr(Path,'glob',forbidden)
    monkeypatch.setattr(Path,'rglob',forbidden)
    view=app.sessions.evidence('session',rid,'output0',detail=DetailRequest('annotation_rationale','3',candidate='C3'))
    assert view.status=='available',view
    candidates=[f for f in view.detail if f.field=='candidate.0']
    assert len(candidates)==1 and candidates[0].value['candidate']['cell_name']=='C3'
    assert candidates[0].source_pointer=='/initial/clusters/0/tests/3'


def test_changed_detail_during_generation_is_rejected(app):
    _,root=publication(app)
    def reply(payload):
        c=next(c for c in payload['evidence']['claims'] if c['field']=='detail.candidate.0')
        path=root/'annotations.json'
        path.write_bytes(path.read_bytes()+b' ')
        return dict(support='supported',paragraphs=[dict(text='The accepted detail is recorded.', kind='finding', citations=[c['claim_id']], comparisons=[])])
    result=ask(app,'a','Why cluster 3?',Model(question(subject='3'),response=reply))
    assert result.status=='unavailable' and result.scientific is None


def test_whole_annotation_rationale_preserves_group_marker_correspondence(app, monkeypatch):
    rid, root = publication(app, candidates=3)
    guarded = forbid_work(app, monkeypatch)
    before = files(app)
    view = guarded.sessions.evidence('session',rid,'output0',
        detail=DetailRequest('annotation_rationale',limit=1))
    assert view.status == 'available', view
    facts = {f.field:f for f in view.detail}
    assert facts['assignment.0'].value['branch_id'] == '3'
    assert facts['assignment.records_omitted'].value == 1
    assert facts['candidate.0'].value['branch_id'] == '3'
    assert facts['candidate.0'].value['candidate']['cell_name'] == 'B'
    assert facts['candidate.0'].value['matched_genes'] == ('MS4A1',)
    assert facts['marker.0'].value['feature'] == 'MS4A1'
    assert any('bounded by branch' in text for text in view.limitations)
    response = ask(guarded,'whole','Which groups were annotated as B cells, and what markers supported those assignments?',
        Model(question(subject=None),['detail.assignment.0','detail.assignment.1','detail.candidate.0','detail.candidate.8']))
    assert response.status == 'answered',response
    assert {c.value['branch_id'] for c in response.scientific.claims} == {'3','7'}
    assert all(c.source['artifact_sha256'] for c in response.scientific.claims)
    assert all(c.source['revision_id'] == rid for c in response.scientific.claims)
    # Science is forbidden; only the ordinary answer Session envelope is written.
    assert all(files(app)[path] == value for path, value in before.items() if '/published/' in path)


def test_column_marker_detail_uses_actual_table_row_pointer(app, monkeypatch):
    from agent.tools.analysis.hierarchical_annotation import annotation_tables
    rid, root = publication(app)
    path = root/'annotations.json'
    value = json.loads(path.read_bytes())
    value['initial']['schema']='marker-candidates.v1'
    for cluster in value['initial']['clusters']:
        cluster['markers'][0].update(identity='MS4A1',exclusion_reason=None,score=3.,pvalue=.001,detection_fractions={})
    packed = annotation_tables(value)
    raw=json.dumps(packed).encode();path.write_bytes(raw)
    # Use the same fixture publication/authority handoff with exact updated pins.
    manifest=json.loads((root/'manifest.json').read_bytes())
    pin=next(p for p in manifest['files'] if p['path']==str(path))
    pin.update(sha256=hashlib.sha256(raw).hexdigest(),size_bytes=len(raw))
    (root/'manifest.json').write_text(json.dumps(manifest))
    # This fixture has a mocked accepted boundary; update its selected result only.
    original=de._detail
    from types import SimpleNamespace
    step=type('Step',(),dict(tool_name='annotate_scATAC_cell_types',verification=SimpleNamespace(artifact_authority=None),result=dict(manifest_path=str(root/'manifest.json'),
        manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),contract_version=manifest['contract_version'])))()
    detail=original(app.sessions,step,DetailRequest('annotation_rationale','3',1))
    facts={f.field:f for f in detail}
    assert facts['marker.0'].value['feature']=='MS4A1'
    assert facts['marker.0'].source_pointer=='/rounds/initial/clusters/0/markers/rows/0'


@pytest.mark.parametrize('limit', [2, 1001, 2000])
def test_historical_histogram_coverage(tmp_path, limit):
    from types import SimpleNamespace
    from agent.tools.data._barcode_qc_contract import CONTRACT, ARTIFACT
    from agent.tools.data.scatac_qc_profile import PROFILE_SHA256
    path = tmp_path / 'lengths.tsv.gz'
    raw = gzip.compress(''.join(f'{i}\t{i*2}\n' for i in range(1,1002)).encode())
    path.write_bytes(raw)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(contract_version=CONTRACT, artifact_type=ARTIFACT, schema_version=1,
        science_profile_sha256=PROFILE_SHA256, histogram=dict(path=path.name,
        sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw)))))
    step = SimpleNamespace(tool_name='compute_scATAC_qc', verification=SimpleNamespace(artifact_authority=None),
        result=dict(manifest_path=str(manifest), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    contract_version=CONTRACT, artifact_type=ARTIFACT, artifact_schema_version=1))
    request = DetailRequest('length_histogram', limit=limit)
    facts = de._detail(None, step, request)
    assert len(facts) == min(1001, limit) + 1
    assert facts[-1].value == 1001 - (len(facts) - 1)
    assert facts[-2].value['fragment_records'] == (len(facts)-1)*2
    path.write_bytes(raw[:-1])
    with pytest.raises(de._Unavailable):
        de._detail(None, step, request)


def test_cluster_review_preserves_full_overview_and_all_pair_evidence():
    from agent.application.cluster_refinement import _generate
    from itertools import combinations
    labels = list(map(str, range(17)))
    pairs = [dict(id=str(i), groups=list(pair), normalized_graph_weight=1, centroid_distance=i)
             for i, pair in enumerate(combinations(labels, 2))]
    evidence = dict(groups=[dict(cluster=l) for l in labels], pairs=pairs, grouping_field='cluster', source='private')
    overview = 'Scientific review. ' * 80

    class Reviewer:
        def complete(self, *, prompt, response_schema):
            offered = json.loads(prompt)['evidence']
            assert offered['pairs'] == pairs and 'source' not in offered
            return json.dumps(dict(language='en', overview=overview.strip(), merges=[
                dict(name='Combined', groups=pairs[-1]['groups'], reason='Connected', evidence=[pairs[-1]['id']])]))

    response = _generate(Reviewer(), 'Review groups', evidence, 'en')
    assert response['overview'] == overview.strip()
    assert response['reasons'][0]['evidence'] == [pairs[-1]]
