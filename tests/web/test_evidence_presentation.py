"""Exercise the evidence download and scientific summary.

Accepted metadata comes from the existing Session/RunStore fixture. DOM and HTTP
are bounded substitutes; genuine Firefox qualification is recorded separately.
"""
import json
import sys
from pathlib import Path

import pytest
from test_requested_presentation import functions

sys.path.insert(0, str(Path(__file__).parents[1] / 'application'))
from test_dialogue_evidence import accepted, forbid_work, files
from agent.application import ResearchAgentApplication, InteractiveAgentApplication
from agent.providers import PlanningModelFactoryRegistry
from rich_helpers import PROFILES


@pytest.fixture
def annotation(tmp_path, monkeypatch):
    app = ResearchAgentApplication(tmp_path / 'workspace')
    app.sessions.create('session')
    rid, _, _ = accepted(app, 'annotate_scATAC_cell_types', overrides=dict(
        n_cells=8, branches_omitted=0,
        branch_summary=[dict(branch_id='cluster/0', level=1, stopping_reason='leaf', n_cells=6, label='CD8 T', status='assigned'),
                       dict(branch_id='cluster/1', level=1, stopping_reason='leaf', n_cells=2, label=None, status='insufficient_evidence')]))
    guarded = forbid_work(app, monkeypatch)
    def forbidden_provider(*args, **kwargs):
        raise AssertionError('Evidence navigation invoked a provider')
    facade = InteractiveAgentApplication(app.workspace_root, model_profiles=PROFILES,
        default_profile_id=PROFILES[0].profile_id, registry=guarded.registry,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': forbidden_provider}))
    before = files(app)
    views = [facade.evidence('session', rid, 'output0', fields=['branch_summary']).to_dict()
             for _ in range(3)]
    assert views[0] == views[1] == views[2] and files(app) == before
    return facade, app, rid, before


def test_evidence_report_matches_every_output_and_the_full_revision(annotation):
    from fastapi.testclient import TestClient
    from agent.web.app import create_app

    facade, app, rid, before = annotation
    url = f'/api/v1/sessions/session/revisions/{rid}'
    with TestClient(create_app(facade)) as client:
        revision = client.get(url).json()
        response = client.get(url + '/evidence-report')
        assert response.status_code == 200, response.text
        assert response.headers['content-disposition'] == 'attachment; filename="evidence-report.json"'
        assert client.get(url + '/evidence-report').content == response.content
        report = response.json()
        assert report['session_id'] == 'session' and report['revision'] == revision
        assert set(report['evidence']) == set(revision['evidence_outputs']) == {'output0'}
        for output, evidence in report['evidence'].items():
            assert evidence == client.get(url + '/evidence', params={'output_name': output}).json()
            assert evidence['source']['verification_checks'] and evidence['limitations']
            assert any(f['field'] == 'branch_summary' for f in evidence['facts'])
        assert client.get('/api/v1/sessions/session/revisions/unknown/evidence-report').status_code != 200
    assert files(app) == before


def test_summary_hides_only_the_single_output_alias_and_keeps_its_facts(annotation):
    from test_requested_presentation import run_render
    facade, _, rid, _ = annotation
    evidence = facade.evidence('session', rid, 'output0', fields=['branch_summary']).to_dict()
    payload = json.dumps(evidence)
    result = run_render(functions('function evidenceValueNode', 'function captureConversationUi') + """
      const evidence = EVIDENCE;
      const group = {label:'output0', canonical_output:'output0', outputs:[{name:'output0'}],
        summary_fields:['branch_summary'], evidence};
      const peer = {...group,label:'Other accepted output',canonical_output:'peer',outputs:[{name:'peer'}]};
      document.createTextNode=text=>({textContent:text});
      const text = id=>JSON.stringify(dom[id].nodes);
""".replace('EVIDENCE', payload) + '''
      const projection = () => {
        renderResultSelection();
        const sections = element("result-facts").nodes.filter(node => node.tag === "section");
        return {headings:sections.flatMap(s => s.nodes.filter(n => n.tag === "h3").map(n => n.textContent)),
          hasFacts:text("result-facts").includes("CD8 T")};
      };
      state.revision.result_groups = [group];
      state.revision.outputs = ["output0", "retained"];
      state.revision.retained_outputs = ["retained"];
      group.label = group.canonical_output;
      const single = projection();
      group.label = "Output 0 method";
      const distinct = projection();
      group.label = group.canonical_output;
      group.evidence = {...evidence, facts:[...evidence.facts,
        {field:"function_name", status:"available", value:"output0"}]};
      const operation = projection();
      group.evidence = evidence;
      state.revision.outputs.push("peer");
      state.revision.result_groups.push(peer);
      return {single, distinct, operation, several:projection()};
    ''')
    assert result['single'] == {'headings': [], 'hasFacts': True}
    assert result['distinct']['headings'] == ['Output 0 method']
    assert result['operation']['headings'] == ['output0']
    assert result['several']['headings'] == ['output0', 'Other accepted output']
