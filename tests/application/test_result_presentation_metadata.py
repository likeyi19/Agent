"""Presentation labels cannot add facts or change an already captured view."""
from dataclasses import replace

import pytest

from agent.application.dialogue_evidence import EvidenceFact
from agent.application.interactive_schemas import EvidenceView, MAX_PRESENTATION_BYTES


def evidence(labels):
    return EvidenceView('analysis', 'revision', 'clusters', 'available',
        facts=(EvidenceFact('n_cells', 'available', 32),), field_labels=labels)


def test_evidence_labels_are_detached_and_immutable_without_changing_facts():
    labels = {'n_cells': 'Cells'}
    view = evidence(labels)
    labels['n_cells'] = 'An unreviewed interpretation'
    assert view.field_labels['n_cells'] == 'Cells'
    with pytest.raises(TypeError):
        view.field_labels['n_cells'] = 'Changed'
    assert view.to_dict()['facts'][0]['value'] == 32
    assert evidence({}).facts == view.facts


@pytest.mark.parametrize('labels', [
    {'invented_biological_conclusion': 'Unsupported conclusion'},
    {'n_cells': ''}, {'n_cells': 'x' * 4097}, {'n_cells': 32},
])
def test_evidence_label_contract_rejects_unoffered_or_unbounded_metadata(labels):
    with pytest.raises((ValueError, TypeError)):
        evidence(labels)


def test_labels_share_the_existing_total_client_projection_byte_limit():
    view = evidence({'n_cells': 'Cells'})
    assert len(str(view.to_dict()).encode()) < MAX_PRESENTATION_BYTES
    # Each field is individually within its label limit; the whole projection
    # must still respect the existing result-view limit.
    fields = tuple(EvidenceFact(f'field-{index}', 'available', index) for index in range(80))
    with pytest.raises(ValueError, match='client byte limit'):
        replace(view, facts=fields, field_labels={fact.field: '界' * 4000 for fact in fields})


def summary_group(name, facts, *, parents=()):
    return dict(handle=name, label=name, canonical_output=name, derived_from=parents,
                outputs=[dict(name=name)],
                evidence={'facts': [dict(field=k, value=v, status='available') for k, v in facts.items()]})


@pytest.mark.parametrize(('facts', 'expected'), [
    (dict(n_cells=90, n_features=64, x_storage_type='csr'), [('n_cells', 90), ('n_features', 64)]),
    (dict(n_cells=90, n_features=0, embedding_dim=512, model_state='pretrained'),
     [('embedding_dim', 512), ('model_state', 'pretrained'), ('n_cells', 90)]),
    (dict(n_cells=90, n_features=0, result_slots=['obsm.X_umap'], measurement='unspecified_retained_measurement'), [('n_cells', 90)]),
    (dict(n_cells=90, n_features=0, result_slots=['obs.leiden'],
          parameters={'grouping_summary': {'n_groups': 3}, 'effective_native_parameters': {'resolution': .75}}),
     [('n_groups', 3), ('resolution', .75), ('n_cells', 90)]),
    (dict(n_cells=90, metrics={'ari': 0., 'nmi': .24}), [('ari', 0.), ('nmi', .24), ('n_cells', 90)]),
    (dict(n_cells=90, n_features=0, x_storage_type='csr'), [('n_cells', 90), ('n_features', 0)]),
])
def test_shared_summary_uses_semantic_roles_and_keeps_measured_zero(facts, expected):
    from agent.application.result_summary import revision_summary

    result = revision_summary([summary_group('selected', facts)], set(), ())
    assert [(r['key'], r['value']) for r in result] == expected


def test_workflow_summary_uses_only_accepted_references_and_retains_independent_populations():
    from agent.application.result_summary import revision_summary

    groups = [
        summary_group('input', dict(n_cells=14)),
        summary_group('filter', dict(n_cells=8, parameters={'population': {'input_barcodes': 14, 'output_barcodes': 8}}),
                      parents=('input',)),
        summary_group('clusters', dict(n_cells=8, n_groups=3), parents=('filter',)),
        summary_group('other', dict(n_cells=8)),
    ]
    projected = revision_summary(groups, {'input'}, [{'output': 'not-published', 'field': 'n_cells'}])
    cells = next(r for r in projected if r['key'] == 'n_cells')
    assert cells['sources'] == ['other']
    assert {(r['key'], r['value']) for r in projected} >= {('input_barcodes', 14), ('retained_barcodes', 8)}
    selected = revision_summary(groups, set(), [{'output': 'clusters', 'field': 'n_groups'}])
    assert [(r['field'], r['value'], r['sources']) for r in selected] == [('n_groups', 3, ['clusters'])]


def test_summary_preserves_semantic_order_and_marks_known_proportions_for_display():
    from agent.application.result_summary import revision_summary

    scored = summary_group('score', dict(nmi=.607, ari=.455, ami=.603, assignment_rate=.85))
    selected = [{'output': 'score', 'field': field} for field in ('assignment_rate', 'ami', 'ari')]
    rows = revision_summary([scored], set(), selected)
    assert [row['key'] for row in rows] == ['assignment_rate', 'ami', 'ari']
    assert rows[0]['format'] == 'percentage' and rows[0]['value'] == .85


def test_classification_metrics_remain_visible_with_selected_summary_facts():
    from agent.application.result_summary import revision_summary

    group = summary_group('eval', dict(evaluation='classification', n_cells=12,
        metrics=dict(accuracy=5/6, macro_f1=.8286, n_cells=12, n_correct=10, balanced_accuracy=5/6)))
    selected = [{'output': 'eval', 'field': 'metrics.balanced_accuracy'}]
    summary = revision_summary([group], set(), selected)
    assert [(r['key'], r['value']) for r in summary] == [
        ('accuracy', 5/6), ('macro_f1', .8286), ('n_evaluated_cells', 12), ('n_correct', 10),
        ('balanced_accuracy', 5/6)]


def test_nested_summary_preserves_scientific_labels_and_equal_values_across_dimensions():
    from agent.application.result_summary import candidates, revision_summary

    scores = dict(mean=0, median=-.25, q1=-.5, q3=.6, evaluated=8)
    group = summary_group('di', dict(metrics={key: scores for key in ('cell_corr', 'feature_corr', 'cell_type_corr')}))
    group['evidence']['source'] = {'tool_name': 'evaluate_cell_predictions'}
    fallback = revision_summary([group], set(), ())
    assert len(fallback) == 6
    assert [row['field'] for row in fallback[:3]] == [f'metrics.{key}.median' for key in
        ('cell_corr', 'feature_corr', 'cell_type_corr')]
    assert [row['value'] for row in fallback] == [-.25, -.25, -.25, 0, 0, 0]
    assert [row['label'] for row in fallback[:3]] == [
        'Cell-wise Pearson correlations · Median', 'cCRE-wise Pearson correlations · Median',
        'Pearson correlations with measured cell-type means · Median']
    fields = [row['field'] for row, _ in candidates(group['evidence'])]
    selected = [dict(output='di', field=field) for field in reversed(fields[3:9])]
    assert [row['field'] for row in revision_summary([group], set(), selected)] == [r['field'] for r in selected]

    subgroup = summary_group('di', dict(metrics={'cell_corr': {'treated': scores, 'control': scores}}))
    subgroup['evidence']['source'] = group['evidence']['source']
    assert [row['label'] for row in revision_summary([subgroup], set(), ())[:2]] == [
        'Cell-wise Pearson correlations / Treated · Median', 'Cell-wise Pearson correlations / Control · Median']


def test_nested_axes_and_unrelated_populations_are_distinct():
    from agent.application.result_summary import revision_summary

    left = summary_group('left', dict(n_cells=10, integration_metrics={'integrated': {'asw': {'mean': 0}},
                                                                    'raw': {'asw': {'mean': 0}}}))
    right = summary_group('right', dict(n_cells=10))
    summary = revision_summary([left, right], set(), ())
    assert {(row['label'], tuple(row['sources'])) for row in summary} == {
        ('Integrated / Asw · Mean', ('left',)), ('Raw / Asw · Mean', ('left',)),
        ('Cells', ('left',)), ('Cells', ('right',))}


@pytest.mark.parametrize('legacy', [False, True])
def test_response_fit_summary_distinguishes_measurement_and_change(legacy):
    from agent.application.result_summary import revision_summary
    signal = dict(measurement='osp_predicted_tfidf', r2_all=0., r2_top1000=.3, wasserstein_top1000=2.,
                  truth_cells=7, predicted_cells=8, evaluation_scope='pooled_query_populations')
    if legacy:
        facts = dict(evaluation=signal)
    else:
        signal.update(change_r2_all=.4, change_r2_top1000=.6)
        facts = dict(evaluation='perturbation_response', metrics=signal)
    rows = revision_summary([summary_group('output', facts)], (), [])
    assert [row['key'] for row in rows] == [
        'r2_all', 'r2_top1000', *([] if legacy else ['change_r2_all', 'change_r2_top1000']),
        'wasserstein_top1000', 'predicted_cells', *(['truth_cells'] if legacy else [])]
    assert rows[0]['value'] == 0.


def test_compound_summary_keeps_primary_outcomes_with_requested_supporting_facts():
    from agent.application.result_summary import revision_summary
    prediction = summary_group('fixed', dict(predicted_cells=8, n_cells=8, observed_stimulated_cells=7,
        measurement='osp_predicted_tfidf', n_features=1000))
    scores = dict(predicted_cells=8, truth_cells=7, resting_cells=6, direction_accuracy={'100': {'up': .5}},
                  change_r2_top1000=.2, r2_all=.1, wasserstein_top1000=1., r2_top1000=.8, change_r2_all=.3)
    evaluation = summary_group('score', dict(metrics=scores), parents=('fixed',))
    selected = [dict(output='fixed', field=field) for field in
                ('predicted_cells', 'observed_stimulated_cells', 'measurement', 'n_features')]
    selected += [dict(output='score', field='metrics.' + field) for field in ('truth_cells', 'resting_cells')]
    rows = revision_summary([prediction, evaluation], (), selected)
    assert [row['key'] for row in rows] == ['r2_all', 'r2_top1000', 'change_r2_all',
        'change_r2_top1000', 'wasserstein_top1000', 'predicted_cells']
    assert rows[0]['label'].startswith('Mean accessibility')
    assert rows[2]['label'].startswith('Mean change')
    assert rows[4]['label'].startswith('Wasserstein distance')


def collection_groups(sizes):
    members = [dict(ordinal=i, name=f'Cohort {i}', n_cells=count) for i, count in enumerate(sizes, 1)]
    groups = []
    for i, name in enumerate(['result', *(m['name'] for m in members)]):
        group = summary_group(name, dict(n_cells=sum(sizes), n_features=4, subsets=members))
        group['evidence']['source'] = dict(output_locator=dict(
            output_key=f'dataset_{i}_path' if i else 'manifest_path'))
        groups.append(group)
    return groups


@pytest.mark.parametrize('sizes', [(3, 9), (6, 6), (5, 4, 3)])
def test_collection_summary_resolves_accepted_members_and_historical_references(sizes):
    from agent.application.result_summary import revision_summary
    groups = collection_groups(sizes)
    legacy = [dict(output=g['canonical_output'], field=f) for f in ('n_cells', 'n_features') for g in groups]
    for selected in ([], legacy[:6], [dict(output='Cohort 1', field='subsets.0.n_cells')]):
        rows = revision_summary(groups, set(), selected)
        assert [(r.get('population'), r['value']) for r in rows if r['key'] == 'n_cells'] == [
            (f'Cohort {i}', n) for i, n in enumerate(sizes, 1)]
        assert [(r['key'], r['value']) for r in rows if r['key'] != 'n_cells'] == [
            ('n_input_cells', sum(sizes)), ('n_features', 4), ('n_subsets', len(sizes))]


def test_collection_member_never_inherits_input_dimensions_when_details_are_omitted():
    from agent.application.result_summary import candidates
    evidence = collection_groups((4, 8))[1]['evidence']
    evidence['facts'][-1].update(status='omitted', value=None)
    assert candidates(evidence) == []


def test_independent_dataset_dimensions_keep_output_identity_and_equal_counts():
    from agent.application.result_summary import revision_summary
    groups = [summary_group(name, dict(n_cells=6, n_features=n)) for name, n in [('PanelA', 4), ('PanelB', 7)]]
    for group in groups:
        group.update(label='Dataset inspection', tool='inspect_scATAC')
    rows = revision_summary(groups, set(), ())
    assert {(r['population'], r['key'], r['value']) for r in rows} == {
        ('PanelA', 'n_cells', 6), ('PanelB', 'n_cells', 6),
        ('PanelA', 'n_features', 4), ('PanelB', 'n_features', 7)}
