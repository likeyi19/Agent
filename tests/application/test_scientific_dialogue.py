"""M16.2 real interfaces with deterministic providers and accepted metadata fixtures."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import subprocess
import sys
from threading import Event

import pytest

from agent.application import ResearchAgentApplication, SessionConflictError
from agent.application import scientific_dialogue as sd
from agent.application.turn_decisions import parse_decision, IntentError
from test_dialogue_evidence import app, accepted, forbid_work


def question(output='r0', subject=None, comparison=None, focus='question'):
    return dict(kind='answer', intent='scientific', target=dict(output=output, subject=subject),
                comparison=comparison, focus=focus)


def choose_result(decision, request):
    """Select the actual handles offered to this scripted researcher."""
    dialogue = request['dialogue']
    groups = dialogue.get('result_groups', ())
    outputs = list({(g.get('version'),g['step_id']):g for g in reversed(groups)}.values())[::-1]
    def select(value):
        if isinstance(value, list):
            return [select(item) for item in value]
        if isinstance(value, dict):
            item = {key:select(v) for key,v in value.items()}
            key = item.get('output')
            if isinstance(key, str) and key[:1] in ('g','r') and key[1:].isdigit():
                rows = groups if key[0]=='g' else outputs
                if int(key[1:]) < len(rows):
                    item['output'] = rows[int(key[1:])]['handle']
            return item
        return value
    return select(decision)


class Model:
    def __init__(self, decision, fields=(), *, support='supported', response=None, started=None, release=None):
        self.decision, self.fields, self.support, self.response = decision, fields, support, response
        self.started, self.release, self.calls = started, release, []

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        self.calls.append(value)
        if 'turn_schema_version' in value:
            choice = self.decision(value) if callable(self.decision) else self.decision
            return json.dumps(dict(turn_schema_version=1, decision=choose_result(choice, value)))
        assert value['dialogue_schema_version'] == 4
        if self.started: self.started.set()
        if self.release: assert self.release.wait(10)
        if self.response is not None:
            result = self.response(value) if callable(self.response) else self.response
            return json.dumps(result)
        ids = [c['claim_id'] for c in value['evidence']['claims'] if not self.fields or c['field'] in self.fields]
        ids = ids[:6]
        meanings = list(value['evidence']['meanings'])
        rows = {c['claim_id']: c for c in value['evidence']['claims']}
        labels = {t['handle']: t['label'] for t in value['evidence']['targets']}
        text = ' '.join(f"{labels[rows[i]['target']]}, group {rows[i]['subject']}: "
                        f"{rows[i].get('semantics', {}).get('label', rows[i]['field'])} = {rows[i]['value']}." for i in ids)
        text += ' ' + ' '.join(v for k,v in value['evidence']['meanings'].items()
                              if not k.startswith('field_definition_'))
        return json.dumps(dict(support=self.support, paragraphs=[dict(text=text,
            kind='finding' if ids else 'limitation', citations=ids, comparisons=[p['id'] for p in value['evidence'].get('comparison', {}).get('pairs', ()) if {p['left'], p['right']} <= set(ids)])]))



def annotation(app, *, omitted=0):
    return accepted(app, 'annotate_scATAC_cell_types', overrides=dict(n_branches=2+omitted,
        branches_omitted=omitted, branch_summary=[
            dict(branch_id='3', level=1, n_cells=8, label='CD8 T', status='assigned', stopping_reason='maximum_levels'),
            dict(branch_id='7', level=1, n_cells=5, label='B cell', status='assigned', stopping_reason='maximum_levels')]))[0]


def ask(app, turn, text, model, **kwargs):
    return app.sessions.respond('session', turn, text, interpreter=model, **kwargs)


def test_annotation_multiturn_subject_pair_provenance_and_limitation(app, monkeypatch):
    rid = annotation(app)
    app = forbid_work(app, monkeypatch)
    first = ask(app, 'a', 'What does cluster 3 show?', Model(question(subject='3'), ['label']))
    assert first.status == 'answered', first
    assert 'group 3' in first.text and 'CD8 T' in first.text
    why = ask(app, 'b', 'Why?', Model(question('@focus'), ['label'], support='insufficient_evidence'))
    assert why.status == 'answered' and why.scientific.support == 'insufficient_evidence'
    from agent.application.dialogue_evidence import RESULT_LIMITATIONS
    assert RESULT_LIMITATIONS['annotate_scATAC_cell_types'] in why.scientific.limitations
    assert any(c.field == 'label' and c.value == 'CD8 T' for c in why.scientific.claims)
    other = ask(app, 'c', 'What about cluster 7?', Model(question('@focus','7',focus='continue'), ['label']))
    assert other.status == 'answered' and 'B cell' in other.text and 'group 7' in other.text
    pair = ask(app, 'd', 'How are the two different?', Model(question('@focus', comparison=dict(output='@previous',subject=None)), ['label','n_cells']))
    assert pair.status == 'answered', pair
    assert {c.subject for c in pair.scientific.claims} == {'3','7'}
    provenance = ask(app, 'e', 'Where did that value come from?', Model(question('@focus'), ['label']))
    assert provenance.scientific.claims[0].source['revision_id'] == rid
    assert provenance.scientific.claims[0].source['pointer'].endswith('/1/label')
    certain = ask(app, 'f', 'Does this prove the biological identity?', Model(question('@focus'), ['label'], support='insufficient_evidence'))
    assert certain.scientific.support == 'insufficient_evidence'
    state = app.sessions.load('session')
    assert state.generation == 1
    for interaction in state.interactions:
        assert 'claims' not in interaction.admitted and 'text' not in interaction.admitted
        assert 'value' not in interaction.admitted and interaction.admitted['target']['revision_id'] == rid
    assert state.interactions[2].admitted['focus'] == 'Why?'
    assert state.interactions[-1].admitted['predecessor'] == 'e'


@pytest.mark.parametrize('tool,values,fields', [
    ('evaluate_cell_clustering', {'n_cells':13,'n_predicted_clusters':3}, ['n_cells','n_predicted_clusters']),
    ('inspect_scATAC', {'n_cells':8,'n_features':15}, ['n_cells','n_features']),
    ('extract_cell_embeddings', {'method':'epizoo','n_cells':10}, ['method','n_cells']),
])
def test_same_dialogue_across_capabilities(app, monkeypatch, tool, values, fields):
    accepted(app, tool, overrides=values)
    app = forbid_work(app, monkeypatch)
    model = Model(question(), fields)
    result = ask(app, 'a', 'What does this result show?', model)
    assert result.status == 'answered', result
    assert {c.field:c.value for c in result.scientific.claims} == {k:values[k] for k in fields}
    prompt = model.calls[-1]
    assert 'source' not in prompt['evidence']['claims'][0]
    assert str(app.workspace_root) not in json.dumps(prompt)
    follow = ask(app, 'b', 'Why?', Model(question('@focus'), fields, support='insufficient_evidence'))
    assert follow.status == 'answered' and follow.scientific.support == 'insufficient_evidence'


def test_filter_cross_revision_counts_and_thresholds(app, monkeypatch):
    def filtered(name, minimum, cells):
        return accepted(app, 'run_snapatac2', name=name, overrides=dict(
            function_name='snapatac2.pp.filter_cells', n_cells=cells,
            parameters=dict(effective_native_parameters=dict(min_tsse=minimum))))[0]
    first = filtered('initial', 4, 12)
    second = filtered('stricter', 5, 8)
    app = forbid_work(app, monkeypatch)
    model = Model(question('r0', comparison=dict(output='r1',subject=None)), ['n_cells','parameters'])
    response = ask(app, 'compare', 'What changed scientifically from the parent?', model)
    assert response.status == 'answered', response
    assert {c.source['revision_id'] for c in response.scientific.claims} == {first,second}
    assert {c.value for c in response.scientific.claims if c.field == 'n_cells'} == {8,12}
    assert {c.value['effective_native_parameters']['min_tsse'] for c in response.scientific.claims if c.field == 'parameters'} == {4, 5}
    follow = ask(app, 'why', 'Why did the selected count decrease?',
        Model(question('@focus', comparison=dict(output='@previous',subject=None)), ['n_cells'], support='insufficient_evidence'))
    assert follow.status == 'answered'
    assert 'version 1' in follow.text and 'version 2' in follow.text


def test_ambiguity_truncation_unavailable_and_incompatible(app, monkeypatch):
    rid = annotation(app, omitted=5)
    guarded = forbid_work(app, monkeypatch)
    assert ask(guarded, 'a', 'Explain cluster 3', Model(question(subject='3'), ['label'])).status == 'answered'
    ambiguous = ask(guarded, 'other', 'What about the other cluster?', Model(question('@focus','@other')))
    assert ambiguous.clarification.reason == 'ambiguous_subject'
    missing = ask(guarded, 'absent', 'What about cluster 99?', Model(question('@focus','99')))
    assert missing.status == 'failed' and missing.error is not None
    # Exact offered identities do not need a second language interpretation.
    selected = ask(guarded, 'selected', 'Explain the other saved population.',
        Model(question('g0','7'), ['label']))
    assert selected.status == 'answered' and selected.scientific.claims[0].subject == '7'
    locator = guarded.sessions.load('session').revisions[0].outputs[0]
    path = guarded._workspace.runs / guarded._workspace.run_digest(locator.run_id) / 'evidence' / 'analysis_evidence.json'
    path.write_bytes(path.read_bytes()+b' ')
    corrupt = ask(guarded, 'corrupt', 'Explain the result', Model(question()))
    assert corrupt.status == 'unavailable'


def test_no_implicit_cross_revision_cluster_correspondence(app, monkeypatch):
    first = annotation(app)
    accepted(app, 'annotate_scATAC_cell_types', name='another', overrides=dict(branches_omitted=0,
        branch_summary=[dict(branch_id='3',n_cells=8,label='other',status='assigned')]))
    guarded = forbid_work(app, monkeypatch)
    result = ask(guarded, 'compare', 'Compare cluster 3 with cluster 3 in the parent.',
        Model(question('r0','3', comparison=dict(output='r1',subject='3'))))
    assert result.status == 'unavailable' and result.error.code == 'INCOMPATIBLE_COMPARISON'



def nnz_response(value, text):
    claim = next(c['claim_id'] for c in value['evidence']['claims'] if c['field'] == 'nnz')
    return dict(support='supported', paragraphs=[dict(text=text, kind='finding', citations=[claim], comparisons=[])])


@pytest.mark.parametrize('term', ['nonzero', 'non-zero', 'non\u2010zero', 'non\u2011zero', 'NON-ZERO'])
def test_nonzero_metric_term_preserves_bound_value_and_prose(app, monkeypatch, term):
    rid = accepted(app, 'inspect_scATAC', overrides=dict(nnz=11535823))[0]
    phrase = f'The metric counts {term} entries.'
    model = Model(question(), response=lambda value: nnz_response(value, phrase))
    response = ask(forbid_work(app, monkeypatch), 'metric', 'Explain the nonzero entry count.', model)
    assert response.status == 'answered', response
    claim, = response.scientific.claims
    assert claim.field == 'nnz' and claim.value == 11535823
    assert claim.source['revision_id'] == rid
    assert claim.source['pointer'] == '/steps/0/facts/nnz'
    assert response.scientific.explanation.endswith(phrase)



def test_reordered_completions_require_explicit_predecessor(app, monkeypatch):
    annotation(app)
    app = forbid_work(app,monkeypatch)
    started, release = Event(), Event()
    with ThreadPoolExecutor() as pool:
        a = pool.submit(ask, app, 'a', 'Explain cluster 3', Model(question(subject='3'), ['label'], started=started, release=release))
        assert started.wait(10)
        b = ask(app, 'b', 'Explain cluster 7', Model(question(subject='7'), ['label']))
        assert b.status == 'answered'
        release.set()
        assert a.result().status == 'answered'
    unclear = ask(app, 'ambiguous', 'Why?', Model(question('@focus')))
    assert unclear.clarification.reason == 'ambiguous_predecessor'
    follow = ask(app, 'continue-a', 'Why?', Model(question('@focus'), ['label']), predecessor_turn_id='a')
    assert follow.status == 'answered' and follow.scientific.claims[0].subject == '3'
    state = app.sessions.load('session')
    assert state.interactions[-1].admitted['predecessor'] == 'a'
    with pytest.raises(SessionConflictError):
        ask(app, 'continue-a', 'Why?', Model(question('@focus')), predecessor_turn_id='b')


def test_fresh_process_followup_without_prose(app):
    annotation(app)
    assert ask(app, 'a', 'Explain cluster 3', Model(question(subject='3'), ['label'])).status == 'answered'
    code = '''
import json, sys
from agent.application import ResearchAgentApplication
from agent.orchestration.runtime import AgentRuntime
from agent.tools.data.authority_context import VerificationContext
def forbidden(*a, **kw): raise AssertionError('science')
AgentRuntime.run = AgentRuntime.resume = VerificationContext.verify = forbidden
def choose_result(decision, request):
    """Select the actual handles offered to this scripted researcher."""
    dialogue = request['dialogue']
    groups = dialogue.get('result_groups', ())
    outputs = list({(g.get('version'),g['step_id']):g for g in reversed(groups)}.values())[::-1]
    def select(value):
        if isinstance(value, list):
            return [select(item) for item in value]
        if isinstance(value, dict):
            item = {key:select(v) for key,v in value.items()}
            key = item.get('output')
            if isinstance(key, str) and key[:1] in ('g','r') and key[1:].isdigit():
                rows = groups if key[0]=='g' else outputs
                if int(key[1:]) < len(rows):
                    item['output'] = rows[int(key[1:])]['handle']
            return item
        return value
    return select(decision)


class Model:
 def complete(self, *, prompt, response_schema):
  p=json.loads(prompt)
  if 'turn_schema_version' in p:
   return json.dumps(dict(turn_schema_version=1, decision=dict(kind='answer',intent='scientific',target=dict(output='@focus',subject=None),comparison=None,focus='question')))
  c=next(c['claim_id'] for c in p['evidence']['claims'] if c['field']=='label')
  return json.dumps(dict(support='insufficient_evidence',paragraphs=[dict(text='The recorded assignment follows.', kind='finding', citations=[c], comparisons=[])]))
app=ResearchAgentApplication(sys.argv[1])
result=app.sessions.respond('session','b','Why?',interpreter=Model())
assert result.status=='answered',result
print(json.dumps(result.scientific.to_dict()))
'''
    run = subprocess.run([sys.executable,'-B','-c',code,str(app.workspace_root)],capture_output=True,text=True,check=True)
    result = json.loads(run.stdout)
    assert result['claims'][0]['subject'] == '3'
    state = app.sessions.load('session')
    assert state.interactions[-1].admitted['predecessor'] == 'a'
    assert all('explanation' not in i.admitted for i in state.interactions)


def test_new_science_routes_to_existing_planner_and_executor(app, tmp_path):
    accepted(app, 'inspect_scATAC')
    import anndata as ad
    from scipy import sparse
    from agent.schemas import AgentPlan, PlanStep
    path = tmp_path / 'input.h5ad'
    ad.AnnData(sparse.csr_matrix([[1,0],[0,2]])).write_h5ad(path)
    calls = []
    from agent.orchestration import LLMPlanner
    class ScientificModel(Model):
        model_id='scripted/inspection'
        def complete(self,*,prompt,response_schema):
            value=json.loads(prompt)
            if 'semantic_prompt_version' in value:
                self.calls.append(value)
                assert 'n_cells' in value['products']['inspect_scATAC']['choices']
                step = dict(step_id='inspect', tool='inspect_scATAC', sources=[dict(target='dataset', source=dict(kind='input', input='input_path'))], control_dependencies=[])
                product = dict(name='inspection', step_id=step['step_id'], product='n_cells', use=[])
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[step],
                    products=[product])))
            return super().complete(prompt=prompt,response_schema=response_schema)
    model = ScientificModel(dict(kind='execute_plan',target='inspect_scATAC'))
    class Planner(LLMPlanner):
        def acquire_candidate(self,request,registry,**kwargs):
            calls.append(request)
            return super().acquire_candidate(request,registry,**kwargs)
    app = ResearchAgentApplication(app.workspace_root, planner=Planner(model))
    result = ask(app, 'science', 'Inspect the supplied matrix.', model, execution_inputs={'input_path':str(path)})
    assert result.kind == 'execute' and result.status == 'activated', result
    assert len(calls) == 1 and calls[0].prompt == 'Inspect the supplied matrix.'
    completions = [p for p in model.calls if 'dialogue_schema_version' in p]
    assert len(completions) == 1 and completions[0]['focus'] == 'completion'
    current = app.sessions.load('session')
    view = app.sessions.evidence('session',current.active_revision_id,'inspection')
    assert view.status == 'available'


def test_question_uses_typed_scientific_answer_without_execution(app, monkeypatch):
    rid = annotation(app)
    app = forbid_work(app,monkeypatch)
    model = Model(question(subject='3'), ['label'])
    result = ask(app, 'q', 'What does cluster 3 show?', model)
    assert result.kind == 'answer' and result.status == 'answered'
    assert result.scientific.claims[0].value == 'CD8 T'
    assert result.scientific.claims[0].source['revision_id'] == rid
    assert len(model.calls) == 2


@pytest.mark.parametrize('utterance', [
    'Compute an explanation of the accepted result for cluster 3.',
    'Inspect what the accepted result establishes for cluster 3.',
])
def test_command_like_scientific_answer_keeps_exact_target_and_subject(app, monkeypatch, utterance):
    rid = annotation(app)
    app = forbid_work(app, monkeypatch)
    model = Model(question(subject='3'), ['label'])
    result = ask(app, 'science', utterance, model)
    assert result.kind == 'answer' and result.status == 'answered'
    claim, = result.scientific.claims
    assert claim.subject == '3' and claim.value == 'CD8 T'
    assert claim.source['revision_id'] == rid
    assert model.calls[-1]['evidence']['targets'][0]['subject'] == '3'
    state = app.sessions.load('session')
    assert state.active_revision_id == rid and state.generation == 1
    assert state.interactions[-1].admitted['intent'] == 'scientific'
    assert len(model.calls) == 2


def test_command_like_scientific_answer_rejects_unoffered_subject(app, monkeypatch):
    annotation(app)
    model = Model(question(subject='99'), ['label'])
    result = ask(forbid_work(app, monkeypatch), 'wrong-subject',
        'Compute an explanation of the accepted result for cluster 3.', model)
    assert result.status == 'failed' and result.error is not None
    assert len(model.calls) == 1


def test_command_like_scientific_answer_requires_accepted_evidence(app, monkeypatch):
    _, path, _ = accepted(app, 'inspect_scATAC')
    path.unlink()
    model = Model(question(), ['n_cells'])
    result = ask(forbid_work(app, monkeypatch), 'missing-evidence',
        'Inspect what the accepted result establishes.', model)
    assert result.status == 'unavailable' and result.scientific is None
    assert len(model.calls) == 1


def test_historical_target_uses_exact_offered_identity_without_lexical_gate(app, monkeypatch):
    accepted(app,'inspect_scATAC',overrides={'n_cells':2})
    accepted(app,'inspect_scATAC',name='next',overrides={'n_cells':4})
    app = forbid_work(app,monkeypatch)
    correct = ask(app,'old','Explain the earlier assay result.',Model(question('r0'),['n_cells']))
    assert correct.status == 'answered' and any('historical' in text for text in correct.scientific.limitations)
    follow = ask(app,'old-follow','Why?',Model(question('@focus'),['n_cells']))
    assert follow.status == 'answered' and follow.scientific.claims[0].value == 2


def test_incompatible_matrix_comparison_and_preferred_context_budget(app, monkeypatch):
    accepted(app,'compute_motif_accessibility',overrides={'assembly':'first'})
    accepted(app,'compute_motif_accessibility',name='next',overrides={'assembly':'second'})
    app = forbid_work(app,monkeypatch)
    compared = ask(app,'comparison','Compare with the parent.',Model(question('r0',comparison=dict(output='r1',subject=None)), ['n_cells']))
    assert compared.status == 'answered'
    assert any('No compatible measurement pairs' in x or 'does not establish common cells' in x for x in compared.scientific.limitations)
    assert ask(app,'bounded','Explain this result',Model(question(),['n_cells'])).status == 'answered'


def test_changed_evidence_is_reloaded_on_followup(app, monkeypatch):
    _, path, _ = accepted(app,'inspect_scATAC')
    app = forbid_work(app,monkeypatch)
    assert ask(app,'a','Explain this result',Model(question(),['n_cells'])).status == 'answered'
    path.write_bytes(path.read_bytes()+b' ')
    model = Model(question('@focus'),['n_cells'])
    assert ask(app,'b','Why?',model).status == 'unavailable'
    assert len(model.calls) == 1


def test_context_includes_detail_and_preserves_whole_summary(app, monkeypatch):
    from agent.application.dialogue_evidence import EvidenceFact
    annotation(app)
    app = forbid_work(app, monkeypatch)
    result = ask(app, 'bounded-detail', 'Explain the annotation.', Model(question(), ['branch_summary']))
    assert result.status == 'answered'
    admitted = dict(app.sessions.load('session').interactions[-1].admitted)
    original = app.sessions.evidence
    def evidence(*args, **kwargs):
        view = original(*args, **kwargs)
        if kwargs.get('detail') is not None:
            return replace(view, status='available', detail=tuple(EvidenceFact(
                f'candidate.{i}', 'available', {'markers': ['GENE'] * 1500},
                f'/candidate/{i}', artifact_name='candidate_evidence', artifact_sha256='a' * 64) for i in range(3)))
        return view
    monkeypatch.setattr(app.sessions, 'evidence', evidence)
    public, claims = sd.context(app.sessions, 'session', admitted)
    assert len(next(c.value for c in claims if c.field == 'branch_summary')) == 2
    assert len([c for c in claims if c.field.startswith('detail.candidate.')]) == 3
    admitted['detail'] = dict(section='annotation_rationale', field=None, other_field=None, limit=8, offset=0)
    explicit, explicit_claims = sd.context(app.sessions, 'session', admitted)
    assert len(json.dumps(explicit).encode()) > 32768
    assert len([c for c in explicit_claims if c.field.startswith('detail.candidate.')]) == 3
    assert len(next(c.value for c in explicit_claims if c.field == 'branch_summary')) == 2


def test_retry_reuses_admitted_references_without_reinterpreting(app, monkeypatch):
    annotation(app)
    app = forbid_work(app,monkeypatch)
    first = ask(app,'a','Explain cluster 3',Model(question(subject='3'),['label']))
    model = Model(None,['label'])
    repeated = ask(app,'a','Explain cluster 3',model)
    assert repeated.status == 'answered' and repeated.scientific.claims == first.scientific.claims
    assert len(model.calls)==1 and 'dialogue_schema_version' in model.calls[0]


def test_comparison_context_allows_exact_partial_fact_without_comparison(app, monkeypatch):
    accepted(app,'inspect_scATAC',overrides={'n_cells':2})
    accepted(app,'inspect_scATAC',name='next',overrides={'n_cells':4})
    def omit(value):
        c=next(c['claim_id'] for c in value['evidence']['claims'] if c['field']=='n_cells' and c['target']=='t0')
        return dict(support='supported',paragraphs=[dict(text='The accepted cell count is recorded.', kind='finding', citations=[c], comparisons=[])])
    model=Model(question('r1',comparison=dict(output='r0',subject=None)),response=omit)
    result = ask(forbid_work(app,monkeypatch),'partial','Compare with the parent.',model)
    assert result.status == 'answered'
    assert len(result.scientific.claims) == 1
    assert result.scientific.claims[0].target == 't0'
    assert result.scientific.claims[0].value == 4


def test_reviewed_metric_meaning_is_scoped_to_its_producer(app, monkeypatch):
    accepted(app, 'initialize_epizoo_species_model', extra_facts={'mapped_fraction': 0.25})
    model = Model(question(), ['mapped_fraction'])
    result = ask(forbid_work(app, monkeypatch), 'metric', 'What does mapping coverage mean?', model)
    assert result.status == 'answered' and result.scientific.claims[0].value == 0.25
    evidence = model.calls[-1]['evidence']
    metric = next(c for c in evidence['claims'] if c['field'] == 'mapped_fraction')
    definition = evidence['meanings'][metric['semantics']['description_ref']]
    assert 'all target features' in definition
    from agent.application.dialogue_evidence import field_semantics
    assert field_semantics(app.registry, 'inspect_scATAC', 'mapped_fraction').get(
        'description_source') != 'reviewed_model_lifecycle'


def test_evidence_changed_during_generation_is_rejected(app, monkeypatch):
    _, path, _ = accepted(app,'inspect_scATAC')
    def response(value):
        path.write_bytes(path.read_bytes()+b' ')
        c=next(c['claim_id'] for c in value['evidence']['claims'] if c['field']=='n_cells')
        return dict(support='supported',paragraphs=[dict(text='The accepted cell count is recorded.', kind='finding', citations=[c], comparisons=[])])
    result=ask(forbid_work(app,monkeypatch),'a','Explain this result.',Model(question('r0'),response=response))
    assert result.status=='unavailable' and result.scientific is None


def test_navigation_during_generation_marks_captured_result_historical(app, monkeypatch):
    original=accepted(app,'inspect_scATAC',overrides={'n_cells':2})[0]
    newer=accepted(app,'inspect_scATAC',name='next',overrides={'n_cells':4})[0]
    app=forbid_work(app,monkeypatch)
    def response(value):
        app.sessions.switch('session','back',original,expected_generation=2)
        c=next(c['claim_id'] for c in value['evidence']['claims'] if c['field']=='n_cells')
        return dict(support='supported',paragraphs=[dict(text='The accepted cell count is recorded.', kind='finding', citations=[c], comparisons=[])])
    result=ask(app,'a','Explain this result.',Model(question('r1'),response=response))
    assert result.status=='answered' and any('historical' in text for text in result.scientific.limitations)
    assert result.scientific.claims[0].value==4
    assert result.scientific.claims[0].source['revision_id']==newer


def test_dialogue_capture_preserves_m15_three_base_output_bound(app, monkeypatch):
    first=accepted(app,'inspect_scATAC',copies=32)[0]
    second=accepted(app,'inspect_scATAC',name='second',copies=32)[0]
    accepted(app,'inspect_scATAC',name='third',copies=32)
    app.sessions.switch('session','back',second,expected_generation=3)
    model=Model(dict(kind='navigate',relation='parent'))
    result=ask(forbid_work(app,monkeypatch),'nav','Go back to the parent version',model)
    assert result.status=='activated',result
    assert len({r['handle'] for r in model.calls[0]['dialogue']['result_groups']})==96
    assert app.sessions.load('session').active_revision_id==first


def test_scientific_wire_is_closed():
    bad = question()
    bad['value'] = 123
    with pytest.raises(IntentError): parse_decision(json.dumps(dict(turn_schema_version=1,decision=bad)))


def test_model_lifecycle_summary_survives_six_source_completion_budget(app,monkeypatch):
    rid = accepted(app, 'initialize_epizoo_species_model', copies=6,
        overrides=dict(method='epizoo', species='Danio rerio'),
        extra_facts=dict(strategy='de_novo', model_state='initialization', mapped_fraction=0.01,
                         optimizer_updates=0, assembly='danRer11'))[0]
    app=forbid_work(app,monkeypatch);revision=app.sessions.load('session').revisions[-1]
    targets=[dict(revision_id=rid,output_name=o.name,accepted_step_sha256=o.accepted_step_sha256,subject=None)
        for o in revision.outputs]
    public,claims=sd.context(app.sessions,'session',dict(target=None,comparison=None),evidence_targets=targets)
    for i in range(6):
        values={c.field:c.value for c in claims if c.target=='t'+str(i)}
        assert values['strategy']=='de_novo' and values['model_state']=='initialization'
        assert values['mapped_fraction']==.01
        assert values['optimizer_updates']==0


def test_pca_method_configuration_stays_whole_in_composed_completion(app, monkeypatch):
    parameters = dict(effective_native_parameters=dict(n_comps=50, zero_center=True,
                                                       svd_solver='arpack', random_state=0), count_slot='X')
    rid = accepted(app, 'run_scanpy', copies=6, overrides=dict(function_name='scanpy.pp.pca',
                                                               parameters=parameters))[0]
    app = forbid_work(app, monkeypatch)
    revision = app.sessions.load('session').revisions[-1]
    targets = [dict(revision_id=rid, output_name=o.name,
        accepted_step_sha256=o.accepted_step_sha256, subject=None) for o in revision.outputs]
    public, claims = sd.context(app.sessions, 'session', dict(target=None, comparison=None),
        evidence_targets=targets)
    for i in range(6):
        values = {c.field: c.value for c in claims if c.target == f't{i}'}
        assert values['parameters'] == parameters


def test_synthesis_answers_readable_operand_and_names_unavailable_result(app, monkeypatch):
    accepted(app, 'inspect_scATAC', overrides={'n_cells': 12})
    _, invalid, _ = accepted(app, 'inspect_scATAC', name='second', overrides={'n_cells': 7})
    invalid.write_text('{}')
    model = Model(question('r0', comparison=dict(output='r1', subject=None)), ['n_cells'])
    result = ask(forbid_work(app, monkeypatch), 'synthesis', 'Explain both accepted results.', model)
    assert result.status == 'answered', result
    evidence = model.calls[-1]['evidence']
    assert len(evidence['targets']) == len(evidence['unavailable_results']) == 1
    assert 'comparison' not in evidence
    assert [claim.value for claim in result.scientific.claims] == [12]
