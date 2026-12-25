"""Scientific answer generation, source binding and freshness."""
import json

import pytest

from agent.application import scientific_dialogue as sd
from test_dialogue_evidence import app, accepted, forbid_work
from test_scientific_dialogue import question, ask, choose_result


def paragraph(text, citations=(), comparisons=(), kind='finding'):
    return dict(text=text, kind=kind, citations=list(citations), comparisons=list(comparisons))


class Model:
    def __init__(self, author, *, choice=None, callback=None):
        self.author, self.choice = author, choice or question()
        self.callback = callback
        self.calls = []

    def complete(self, *, prompt, response_schema):
        p = json.loads(prompt)
        self.calls.append(p)
        if 'turn_schema_version' in p:
            return json.dumps(dict(turn_schema_version=1, decision=choose_result(self.choice,p)))
        if self.callback:
            self.callback()
        return json.dumps(self.author(p['evidence']))


def annotation_answer(e):
    facts = {c['field']: c for c in e['claims']}
    for field in ('branches_omitted','n_cells','inherited_label_cells','levels_reached'):
        assert facts[field]['semantics']['description_source'] == 'reviewed_native_annotation_summary'
    assert facts['branches_omitted']['semantics']['kind'] == 'summary_coverage'
    return dict(support='supported', paragraphs=[paragraph(
        'The hierarchical result retains 1004 cells and reaches 2 levels. '
        'There are 12 cells with inherited ancestor labels. The 2 omitted branches are display records, not missing populations. '
        'Computational labels do not establish independently validated biological identities.',
        [facts[f]['claim_id'] for f in ('n_cells','levels_reached','inherited_label_cells','branches_omitted')])])



def test_annotation_semantics_natural_numbers_categories_and_exact_identity(app, monkeypatch):
    rid, _, _ = accepted(app, 'annotate_scATAC_cell_types', overrides=dict(
        n_branches=52, branches_omitted=2, n_cells=1004, levels_reached=2,
        inherited_label_cells=12, branch_summary=[]))
    model = Model(annotation_answer)
    outcome = ask(forbid_work(app, monkeypatch), 'answer', 'Explain annotation.', model)
    assert outcome.status == 'answered'
    assert '1004' in outcome.text and 'inherited' in outcome.text
    assert all(c.source['revision_id'] == rid and c.source['evidence_sha256'] for c in outcome.scientific.claims)
    assert len(model.calls) == 2  # Interpretation and answer generation.


def test_evidence_changed_during_generation_withholds_answer(app, monkeypatch):
    _, path, _ = accepted(app, 'inspect_scATAC', overrides={'n_cells':2})
    def author(e):
        c = next(c for c in e['claims'] if c['field'] == 'n_cells')
        return dict(support='supported', paragraphs=[paragraph('There are 2 cells.', [c['claim_id']])])
    model = Model(author, callback=lambda: path.write_bytes(path.read_bytes() + b' '))
    result = ask(forbid_work(app, monkeypatch), 'changed', 'Explain.', model)
    assert result.status == 'unavailable'


@pytest.mark.parametrize('change', [
    lambda p: p.update(citations=['forged']),
    lambda p: p.update(comparisons=['unoffered']),
    lambda p: p.update(citations=[]),
    lambda p: p.update(value=999),
    lambda p: p.update(subject='another group'),
])
def test_structural_forgery_rejected(app, monkeypatch, change):
    accepted(app, 'inspect_scATAC')
    def author(e):
        p = paragraph('The accepted result contains 2 cells.', [e['claims'][0]['claim_id']])
        change(p)
        return dict(support='supported', paragraphs=[p])
    model = Model(author)
    outcome = ask(forbid_work(app, monkeypatch), 'bad', 'Explain.', model)
    assert outcome.status == 'unavailable'
    assert len(model.calls) == 2


def test_comparison_requires_both_exact_operands():
    claims = tuple(sd.ScientificClaim(f'c{i}', f't{i}', None, 'n_cells', 2,
        dict(revision_id=f'r{i}')) for i in range(2))
    public = dict(scope='accepted_persisted_summary', limitations=[],
        comparison=dict(mode='direct_accepted_operands', pairs=[dict(id='p0', left='c0', right='c1', relationship='equal')]))
    value = dict(support='supported', paragraphs=[paragraph('Both have 2 cells.', ['c0'], ['p0'])])
    with pytest.raises(sd._AnswerFailure, match='missing_operand'):
        sd.render_response(value, public, claims)
    value['paragraphs'][0]['citations'].append('c1')
    assert sd.render_response(value, public, claims).claims == claims


def test_interpreter_receives_native_defaults_without_claiming_user_input():
    import inspect
    from agent.application.dialogue_execution import scientific_parameters
    from agent.orchestration import build_default_tool_registry
    registry = build_default_tool_registry()
    rows = scientific_parameters(registry)
    by_id = {(r['tool'], r['argument']): r for r in rows}
    for row in rows:
        tool = registry.get(row['tool'])
        argument = {**tool.required_arguments, **tool.optional_arguments}[row['argument']]
        if argument.planning.default_when_omitted is not inspect.Parameter.empty:
            assert 'default_when_omitted' in row
        assert 'value' not in row and 'literal' not in row
    assert by_id['cluster_cells','resolution']['default_when_omitted'] == 1.0
    assert by_id['select_scATAC_cells','min_qc_fragment_records']['default_when_omitted'] == 1000


@pytest.mark.parametrize('arguments', [{}, {'min_qc_fragment_records': 1700, 'min_tss_flank_evidence': 20}])
def test_threshold_origin_semantics_use_pinned_effective_values(app, monkeypatch, arguments):
    from agent.tools.data.scatac_selection_profile import thresholds
    effective = thresholds(arguments)
    accepted(app, 'select_scATAC_cells', arguments=arguments,
             extra_facts={'effective_thresholds': effective})
    def author(e):
        facts = {c['field']: c for c in e['claims']}
        assert facts['effective_thresholds.min_qc_fragment_records']['value'] == arguments.get('min_qc_fragment_records', 1000)
        assert facts['effective_thresholds.min_tss_enrichment.numerator']['value'] == 4
        assert facts['effective_thresholds.min_tss_enrichment.denominator']['value'] == 1
        assert facts['effective_thresholds.max_qc_fragment_records']['value'] is None
        assert facts['effective_thresholds.min_tss_flank_evidence']['value'] == arguments.get('min_tss_flank_evidence')
        for name in ('min_qc_fragment_records', 'min_tss_enrichment', 'min_tss_flank_evidence', 'max_qc_fragment_records'):
            fact = facts['selection_threshold_origins.' + name]
            assert fact['value'] == ('explicit_execution_argument' if name in arguments else 'existing_owner_default')
            description = e['meanings'][fact['semantics']['description_ref']]
            assert 'effective_thresholds.' + name in description
            assert 'non-null threshold is enabled' in description
            assert 'null denotes a disabled optional filter' in description
            assert 'not current defaults' in description
        return dict(support='supported', paragraphs=[paragraph('The accepted effective thresholds are recorded.',
            [facts['effective_thresholds.min_qc_fragment_records']['claim_id']])])
    assert ask(forbid_work(app, monkeypatch), 'thresholds', 'Explain the effective thresholds.', Model(author)).status == 'answered'


@pytest.mark.parametrize('mode', ['direct_accepted_operands', 'descriptive_accepted_operands', 'independent_accepted_facts'])
@pytest.mark.parametrize('scope', ['partial', 'independent', 'insufficient'])
def test_comparison_context_does_not_require_comparison_composition(mode, scope):
    claims = tuple(sd.ScientificClaim(f'c{i}', f't{i}', None, 'n_cells', 2, {}) for i in range(2))
    public = dict(scope='accepted_persisted_summary', limitations=[], comparison=dict(mode=mode, pairs=[]))
    rows = [paragraph('Result A records 2 cells.', ['c0'])]
    if scope == 'independent':
        rows.append(paragraph('Result B records 2 cells.', ['c1']))
    elif scope == 'insufficient':
        rows = [paragraph('Cell correspondence is not established by this context.', kind='limitation')]
    result = sd.render_response(dict(support='insufficient_evidence' if scope == 'insufficient' else 'supported',
                                    paragraphs=rows), public, claims)
    assert len(result.claims) == {'partial': 1, 'independent': 2, 'insufficient': 0}[scope]


def test_invalid_later_guidance_candidate_withholds_candidate_set(app, monkeypatch):
    from test_scientific_guidance import Model as GuidanceModel, ask as guide, guard
    accepted(app, 'inspect_scATAC')
    result = guide(guard(app, monkeypatch), model=GuidanceModel(tools=('inspect_scATAC', 'evaluate_cell_clustering'),
        attack=lambda r:r['candidates'][1]['explanation']['paragraphs'][0].update(citations=['forged'])))
    assert result.status == 'unavailable'


def test_guidance_freshness_after_generation(app, monkeypatch):
    from test_scientific_guidance import Model as GuidanceModel, ask as guide, guard
    _, path, _ = accepted(app, 'inspect_scATAC')
    class Changed(GuidanceModel):
        def complete(self, *, prompt, response_schema):
            if 'guidance_schema_version' in json.loads(prompt):
                path.write_bytes(path.read_bytes() + b' ')
            return super().complete(prompt=prompt, response_schema=response_schema)
    result = guide(guard(app, monkeypatch), model=Changed(tools=('inspect_scATAC', 'evaluate_cell_clustering')))
    assert result.status == 'unavailable' and result.guidance is None
    assert app.sessions.load('session').interactions[-1].guidance_candidates is None


@pytest.mark.parametrize('utterance,text', [
    ('解释此结果。','此结果保留了 2 个细胞。'),
    ('Explain this result.','This result retains 2 cells.'),
])
def test_existing_grounded_response_keeps_researcher_language(app,monkeypatch,utterance,text):
    accepted(app,'inspect_scATAC',overrides={'n_cells':2})
    def author(e):
        claim=next(c for c in e['claims'] if c['field']=='n_cells')
        return dict(support='supported',paragraphs=[paragraph(text,[claim['claim_id']])])
    model=Model(author)
    outcome=ask(forbid_work(app,monkeypatch),'language',utterance,model)
    assert outcome.status=='answered' and outcome.text==text
    assert len(model.calls)==2


def test_related_paragraphs_delivered_together_with_exact_citation(app, monkeypatch):
    rid, _, _ = accepted(app, 'inspect_scATAC', overrides={'n_cells': 2})
    texts = ('The accepted matrix contains two cells.',
             'For those cells, the inspection did not establish biological identity.')
    def author(evidence):
        count = next(c for c in evidence['claims'] if c['field'] == 'n_cells')
        return dict(support='insufficient_evidence', paragraphs=[
            paragraph(texts[0], [count['claim_id']]), paragraph(texts[1], kind='limitation')])

    model = Model(author)
    guarded = forbid_work(app, monkeypatch)
    before = guarded.sessions.load('session')
    outcome = ask(guarded, 'parts', 'How many cells are there and what are their identities?', model)
    assert outcome.status == 'answered' and outcome.text == '\n\n'.join(texts)
    assert outcome.scientific.support == 'insufficient_evidence'
    claim, = outcome.scientific.claims
    assert claim.field == 'n_cells' and claim.value == 2 and claim.source['revision_id'] == rid
    assert len(model.calls) == 2 and 'dialogue_schema_version' in model.calls[-1]
    after = guarded.sessions.load('session')
    assert (after.turns, after.revisions, after.generation) == (before.turns, before.revisions, before.generation)


def test_visual_answer_delivers_composed_artifacts_with_original_turn(app, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock

    rid, _, _ = accepted(app, 'inspect_scATAC')
    guarded = forbid_work(app, monkeypatch)
    model = Model(lambda e: dict(support='supported', paragraphs=[
        paragraph('The cell count is recorded.', [next(c['claim_id'] for c in e['claims'] if c['field'] == 'n_cells')])]))
    ask(guarded, 'read', 'Explain this result.', model)
    state = guarded.sessions.load('session')
    original = state.interactions[-1]
    interaction = replace(original, admitted=dict(original.admitted, visualization={'coordinates': 'selected'}))
    # Exercise the language/delivery handoff separately from the figure renderer.
    artifacts = ('pinned-figure',)
    compose = Mock(return_value=(artifacts, ()))
    monkeypatch.setattr(sd, '_compose_presentation', compose)
    context = Mock(wraps=sd.context)
    monkeypatch.setattr(sd, 'context', context)
    model.calls.clear()
    result = sd.answer(guarded.sessions, 'session', interaction, model)
    compose.assert_called_once_with(guarded.sessions, 'session', interaction, model)
    assert len(model.calls) == 1 and result.status == 'answered'
    assert result.artifacts == artifacts and result.scientific.claims[0].source['revision_id'] == rid
    assert context.call_count == 2
    for call in context.call_args_list:
        assert call.args[2]['presentation_turn_id'] == original.turn_id
        assert tuple(call.args[2]['presentation_artifacts']) == artifacts
    assert guarded.sessions.load('session') == state
