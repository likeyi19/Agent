import json
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog
from scipy.spatial.distance import cdist

from agent.tools.models import ccre_knockout as ko


@pytest.mark.parametrize('global_mode', [False, True])
def test_fixed_frequency_ranking(global_mode):
    measured = np.array([[4, 2, 1, 0], [15, 0, 2, 0]])
    counts = ko.measurements(measured)
    frequency = np.array([2, 10, 3, 6]) if global_mode else None
    weights = ko.frequencies(counts, frequency)
    expected = np.array(frequency if global_mode else [19, 2, 3, 1])
    np.testing.assert_array_equal(weights, expected)
    tfidf = np.log1p(10000 * measured / measured.sum(1)[:, None] / expected)
    order = np.argsort(-tfidf, axis=1, kind='stable')
    assert ko.sentences(counts, weights, 8) == [
        (indices[row[indices] > 0] + 4).tolist() for row, indices in zip(tfidf, order)
    ]
    assert ko.sentences(ko.measurements([[0, 0, 0, 7]]), weights, 3) == [[7]]
    np.testing.assert_array_equal(counts.toarray(), measured)
    np.testing.assert_array_equal(weights, expected)


def test_joint_inference_no_refill_noop_and_random_counts():
    raw = np.array([[8, 7, 6, 1], [0, 5, 2, 1], [0, 0, 0, 0]])
    matrix = ko.measurements(raw)
    calls = []

    def infer(rows):
        calls.append(rows)
        return np.array([[sum(r), np.prod(r or [1]), len(r)] for r in rows], dtype=np.float32)

    args = dict(
        targets=['a', 'b', 'd'],
        scenario_mode='both',
        combinations={'ab': ['a', 'b']},
        seed=99,
        max_length=4,
        random_repeats=2,
    )
    state = np.random.get_state()
    try:
        np.random.seed(17)
        output, coverage, table, metrics = ko.simulate(
            matrix, pd.DataFrame(index=list('xyz')), pd.Index(list('abcd')), np.ones(4), args, infer
        )
    finally:
        np.random.set_state(state)
    assert calls[0] == [[4, 6], [5, 6], []]
    for label in json.loads(output.uns['scenarios_json']):
        subset = table[table.embedding == label['embedding']]
        for i, encoded in enumerate(subset.deleted_token_ids):
            deletion = json.loads(encoded)
            row = calls[0][i]
            n = sum('abcd'[t - 4] in label['targets'] for t in row)
            assert len(set(deletion)) == len(deletion) == n
            remaining = [t for t in row if t not in deletion]
            actual = output.obsm[label['embedding']][i]
            np.testing.assert_array_equal(actual, [sum(remaining), np.prod(remaining or [1]), len(remaining)])
    absent = next(s for s in metrics if s['scenario'] == 'd')
    assert absent['affected_euclidean'] == {'n': 0}
    assert absent['all_euclidean']['max'] == 0
    assert coverage.set_index('target').loc['d', ['accessible_cells', 'effective_cells']].tolist() == [2, 0]
    assert ko.edit([[9, 6, 4, 8]], {9, 4}) == ([[6, 8]], [[9, 4]], [0])
    np.testing.assert_array_equal(matrix.toarray(), raw)
    with pytest.raises(ValueError, match='Unresolved canonical'):
        ko.simulate(
            matrix,
            output.obs,
            pd.Index(list('abcd')),
            np.ones(4),
            dict(args, targets=['missing'], combinations=None),
            infer,
        )


def independent_plan(cost):
    n, m = cost.shape
    constraints = np.vstack([np.repeat(np.eye(n), m, axis=1), np.tile(np.eye(m), n)])
    result = linprog(cost.ravel(), A_eq=constraints, b_eq=np.r_[np.full(n, 1 / n), np.full(m, 1 / m)])
    assert result.success
    return result.x.reshape(n, m)


def test_uniform_transport_and_continuous_neighbors():
    x = np.array([[1, 2], [6, 1], [1, 4], [5, 1], [1, 1]], dtype=float)
    a, b = np.arange(2), np.arange(2, 5)
    cost = cdist(x[a], x[b], 'cosine')
    plan = independent_plan(cost)
    pairs = ko.match_states(x, a, b)
    np.testing.assert_allclose(pairs.transport_mass, plan.max(axis=0))
    np.testing.assert_array_equal(pairs.a_index, a[plan.argmax(axis=0)])
    np.testing.assert_allclose(pairs.cosine_cost, cost[plan.argmax(axis=0), np.arange(3)])
    euclidean = cdist(x[a], x[b])
    assert ko.wasserstein(x[a], x[b]) == pytest.approx(np.sum(euclidean * independent_plan(euclidean)))
    p = np.array([0.02, 0.25, 0.98])
    for k in (1, 2, 20):
        scores, indices, d = ko.state_scores(x[b], p, {'baseline': x[a]}, k)['baseline']
        expected = np.argsort(euclidean, axis=1)[:, :k]
        np.testing.assert_array_equal(indices, expected)
        np.testing.assert_allclose(d, np.take_along_axis(euclidean**2, expected, axis=1))
        np.testing.assert_allclose(scores, p[expected].mean(axis=1))


@pytest.mark.parametrize('p,capacity', product([0, 0.35, 1], [0, 3, 12]))
def test_sparse_synthetic_lineage_and_endpoints(p, capacity):
    counts = ko.measurements([[5, 4, 2, 0, 0], [0, 6, 9, 3, 1]])
    pairs = pd.DataFrame({'a_index': [0], 'b_index': [1]})
    matrix, lineage = ko.synthetic(counts, ['A', 'B'], pairs, 4, p, 8, capacity + 2, query=True)
    for row, record in zip(matrix, lineage.itertuples()):
        assert record.source_a == 'A' and record.source_b == 'B' and record.requested == p
        assert row.nnz == record.sampled_a + record.sampled_b <= capacity
        for j, v in zip(row.indices, row.data):
            assert v in (counts[0, j], counts[1, j])
        if row.nnz:
            assert record.realized == record.sampled_b / row.nnz
        else:
            assert np.isnan(record.realized)
        if p in (0, 1):
            np.testing.assert_array_equal(row.data, counts[int(p), row.indices].toarray().ravel())


def test_intersection_allocation_and_reproducible_query():
    counts = ko.measurements([[2, 3, 4, 5, 0, 0, 0], [0, 1, 6, 0, 7, 8, 9]])
    pairs = pd.DataFrame(dict(a_index=[0], b_index=[1]))
    actual, lineage = ko.synthetic(counts, ['a', 'b'], pairs, 3, 0.5, 314, 9, query=True)
    rng = np.random.default_rng(np.random.SeedSequence([314, 1]))
    for i in range(3):
        a, b = counts.toarray()
        shared = rng.permutation([1, 2])
        # Both common features are allocated once. Two exclusive features are
        # drawn per source, limited by State A's two exclusive available cCREs.
        left = np.r_[shared[:1], rng.choice([0, 3], 2, replace=False)]
        right = np.r_[shared[1:], rng.choice([4, 5, 6], 2, replace=False)]
        expected = np.zeros(7)
        expected[left] = a[left]
        expected[right] = b[right]
        np.testing.assert_array_equal(actual.getrow(i).toarray().ravel(), expected)
        assert lineage.iloc[i].realized == 0.5


def test_overlap_resolution_respects_half_open_boundaries(tmp_path):
    from agent.tools.analysis.knockout_targets import region_candidates

    bed = tmp_path / 'canonical.bed'
    bed.write_text('chr1\t5\t10\nchr1\t10\t12\nchr2\t5\t10\n')
    rows = region_candidates(['chr1:6-11'], bed)
    assert [(r['target'], r['overlap_bp'], r['token_id']) for r in rows] == [
        ('chr1:5-10', 4, 4),
        ('chr1:10-12', 1, 5),
    ]
    with pytest.raises(ValueError, match='No canonical'):
        region_candidates(['chr1:12-15'], bed)


def test_independent_state_files_can_share_barcodes():
    import anndata as ad
    from agent.tools.analysis.knockout_study import combine_states

    first = ad.AnnData(ko.measurements([[2, 0]]), obs=pd.DataFrame(index=['barcode']))
    second = ad.AnnData(ko.measurements([[0, 3]]), obs=pd.DataFrame(index=['barcode']))
    params = dict(state_column=None, state_a='first', state_b='second')
    merged = combine_states(first, second, params)
    assert merged.obs_names.is_unique and merged.obs.source_cell_id.tolist() == ['barcode'] * 2
    assert merged.obs.state.tolist() == ['first', 'second']
    np.testing.assert_array_equal(merged.X.toarray(), [[2, 0], [0, 3]])


def test_direct_coordinate_text_and_structured_custom_choices():
    first, second = 'chr1:10-20', 'chrX:1-4'
    for value in (
        [first, second],
        json.dumps([first, second]),
        f'{first} and {second}',
        f'{first},\n{second}',
    ):
        assert ko.target_list(value) == [first, second]
        assert ko.scenarios(value, 'custom', {'paired': [second, first]}) == {'paired': [second, first]}
    with pytest.raises(ValueError, match='distinct'):
        ko.target_list([first, first])


def test_prior_global_embeddings_require_identical_ranked_sequences(tmp_path):
    import anndata as ad
    from agent.tools.analysis.knockout_study import _previous_embeddings
    from agent.tools.models.epiagent import encoder_settings

    weights = np.array([1.0, 1.0, 1.0])
    freq = tmp_path / 'frequency.npy'
    np.save(freq, weights)
    source = ad.AnnData(ko.measurements([[0, 2, 1], [5, 1, 0]]))
    values = np.arange(1024, dtype=np.float32).reshape(2, 512)
    previous = ad.AnnData(obs=source.obs.copy(), obsm={'X_epiagent': values})
    path = tmp_path / 'embedding.h5ad'
    previous.write_h5ad(path)
    bindings = {
        k: dict(path=str(f), sha256=k) for k, f in [('frequency', freq), ('vocabulary', tmp_path / 'bed')]
    }
    options = dict(tfidf_mode='global', max_length=8, baseline_embedding_path=path)
    provenance = dict.fromkeys(
        (
            'method',
            'species',
            'assembly',
            'checkpoint_sha256',
            'source_sha256',
            'measured_source_sha256',
            'preparation',
            'model_resource',
            'max_length',
            'device',
            'batch_size',
        ),
        'identical',
    )
    provenance.update(max_length=8, encoder=encoder_settings(dict(num_attention_heads=2)))
    manifest = dict(provenance=provenance.copy(), sources=list(bindings.values()))
    rows = ko.sentences(source.X, weights, 8)
    assert np.array_equal(_previous_embeddings(source, rows, bindings, manifest, provenance, options), values)
    relocated = dict(manifest, sources=[dict(pin, path='/old/location') for pin in bindings.values()])
    other_runtime = dict(provenance, device='cpu', batch_size=2, model_resource='new-id', max_length=10,
                         model_config_sha256='same-settings-different-metadata',
                         encoder=encoder_settings(dict(num_attention_heads=2, use_flash_attn=True, note='copy')))
    assert np.array_equal(
        _previous_embeddings(source, rows, bindings, relocated, other_runtime, options), values
    )
    assert (
        _previous_embeddings(
            source, rows, bindings, manifest, dict(provenance, checkpoint_sha256='new'), options
        )
        is None
    )
    changed = dict(provenance, encoder=encoder_settings(dict(num_attention_heads=4)))
    assert _previous_embeddings(source, rows, bindings, manifest, changed, options) is None
    for role in ('frequency', 'vocabulary'):
        changed = dict(bindings, **{role: dict(bindings[role], sha256='different')})
        assert _previous_embeddings(source, rows, changed, manifest, provenance, options) is None
    assert _previous_embeddings(source, rows[::-1], bindings, manifest, provenance, options) is None
    assert np.array_equal(
        _previous_embeddings(source, rows, bindings, manifest, provenance, dict(options, tfidf_mode='local')),
        values,
    )
    assert (
        _previous_embeddings(
            source,
            rows,
            bindings,
            dict(manifest, provenance=dict(provenance, max_length=3)),
            provenance,
            options,
        )
        is None
    )


def test_direct_coordinates_are_checked_before_execution(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    from agent.orchestration.scientific_inputs import ScientificInputRequired
    from agent.tools.analysis import knockout_targets

    bed = tmp_path / 'vocabulary.bed'
    bed.write_text('chr1\t10\t20\nchr1\t30\t40\n')
    vocabulary = {'path': str(bed), 'sha256': hashlib.sha256(bed.read_bytes()).hexdigest()}
    entry = {'resource': {'files': {'vocabulary': vocabulary}}}
    monkeypatch.setattr(knockout_targets, 'library', lambda: SimpleNamespace(get=lambda key: entry))
    knockout_targets.prepare({'targets': 'chr1:10-20 and chr1:30-40'}, None, 'test')
    with pytest.raises(ScientificInputRequired) as correction:
        knockout_targets.prepare({'targets': 'chr1:10-21'}, None, 'test')
    assert 'chr1:10-21' in str(correction.value)


@pytest.mark.parametrize('changed', ['frequency', 'encoder'])
def test_sorted_manifest_replay_preserves_scenario_controls_and_complete_scoring_evidence(tmp_path, changed):
    import anndata as ad
    from agent.tools.analysis import knockout_study as study
    from agent.tools.analysis.sequence_prediction import write
    from agent.tools.models import knockout_figures as figures

    first, second = 'chr1:1-2', 'chr1:3-4'
    pop = ad.AnnData(ko.measurements([[1, 1], [1, 1]]), var=pd.DataFrame(index=[first, second]))
    weights = np.ones(2)

    def infer(rows):
        return np.asarray([[sum(5 if t == 4 else 2 for t in row), 0.0] for row in rows], np.float32)

    settings = dict(
        targets=[first, second],
        scenario_mode='custom',
        combinations={'zeta': [first], 'alpha': [second]},
        random_repeats=2,
        seed=17,
    )
    saved, *_ = ko.simulate(pop.X, pop.obs, pop.var_names, weights, dict(settings, max_length=3), infer)
    kr, rr, out = [tmp_path / k for k in ('knockout', 'reference', 'shift')]
    for path in (kr, rr, out):
        path.mkdir()
    saved.write_h5ad(kr / 'knockout.h5ad')
    pop.write_h5ad(kr / 'population.h5ad')
    old = dict(vocabulary_sha256='axis', frequency_sha256='old', checkpoint_sha256='m', max_length=3)
    old['encoder'] = dict(num_attention_heads=2)
    new = dict(old, frequency_sha256='new', max_length=4)
    if changed == 'encoder':
        old['max_length'] = 4
        new = dict(old, encoder=dict(num_attention_heads=4))
    write(kr / 'manifest.json', dict(provenance=dict(old, scenarios=settings)))
    parent = json.loads((kr / 'manifest.json').read_text())
    assert list(parent['provenance']['scenarios']['combinations']) == ['alpha', 'zeta']
    ref = ad.AnnData(
        obs=pd.DataFrame({'requested': [0.0, 0.25, 1.0]}, index=['two', 'five', 'seven']),
        obsm={'X_reference': np.array([[2, 0], [5, 0], [7, 0]], dtype=np.float32)},
    )
    assert figures.fit_projection(ref)
    ref.write_h5ad(rr / 'reference.h5ad')
    published = ad.read_h5ad(kr / 'knockout.h5ad')
    labels = json.loads(published.uns['scenarios_json'])
    assert all(label['scenario_type'] == 'custom' for label in labels)
    scored, metrics = study._analyze_shift(
        published,
        labels,
        weights,
        dict(k=1, max_length=4, knockout_sha256='KO', reference_sha256='REF'),
        out,
        infer,
        dict(
            knockout=parent,
            reference=dict(provenance=new, arguments=dict(state_a='Resting', state_b='Active')),
        ),
        dict(reference=rr, knockout=kr),
    )
    comparison = ad.read_h5ad(out / 'comparison.h5ad')
    assert json.loads(comparison.uns['scenarios_json']) == labels
    cells = pd.read_csv(out / 'comparison-cells.tsv.gz', sep='\t')
    coverage = pd.read_csv(out / 'comparison-coverage.tsv.gz', sep='\t')
    assert coverage.effective_cells.tolist() == [2, 2] and coverage.accessible_cells.tolist() == [2, 2]
    scenarios = pd.read_csv(out / 'comparison-scenarios.tsv.gz', sep='\t')
    assert scenarios.scenario.tolist() == ['zeta'] * 3 + ['alpha'] * 3
    assert scenarios.actual_deletions.tolist() == [2] * 6
    rng = np.random.default_rng(17)
    neighbors = pd.read_csv(out / 'neighbors.tsv.gz', sep='\t')
    for label in labels:
        key = label['embedding']
        deleted = (
            [rng.choice([4, 5], 1, replace=False).item() for _ in range(2)]
            if label['random_repeat']
            else [4 if label['scenario'] == 'zeta' else 5] * 2
        )
        block = cells[cells.embedding == key]
        assert [json.loads(v)[0] for v in block.deleted_token_ids] == deleted
        after = np.where(np.array(deleted) == 4, 2, 5)
        np.testing.assert_array_equal(comparison.obsm[key][:, 0], after)
        np.testing.assert_array_equal(block.euclidean, 7 - after)
        np.testing.assert_array_equal(scored.obsm[key][:, 2], np.where(after == 2, -1.0, -0.75))
        assert neighbors[neighbors.embedding == key].reference_id.tolist() == [
            'two' if n == 2 else 'five' for n in after
        ]
    assert metrics['knockout_evidence']['context']['seed'] == 17
    for key in ('frequency_sha256', 'encoder'):
        assert metrics['knockout_evidence']['context'][key] == new[key]


@pytest.mark.parametrize('comparable', [True, False])
@pytest.mark.parametrize('plot', [True, False])
def test_experimental_contexts_count_both_sides_without_empty_metrics(tmp_path, comparable, plot):
    import anndata as ad
    from agent.tools.analysis import knockout_study as study

    query = ad.AnnData(
        obs=pd.DataFrame({'batch': ['a', 'b', pd.NA]}),
        obsm=dict(
            X_original=np.array([[0.0, 0], [2.0, 0], [1.0, 0]]),
            edited=np.array([[1.0, 0], [0.0, 0], [1.0, 0]]),
        ),
    )
    batches = ['a' if comparable else 'c', 'd', np.nan]
    data = ad.AnnData(
        ko.measurements([[1], [2], [1]]),
        obs=pd.DataFrame(dict(batch=batches, condition=pd.array(['drug'] * 3, dtype='string'))),
    )
    label = dict(scenario='promoter', embedding='edited', targets=['chr1:1-2'], random_repeat=0)
    _, m = study._evaluate(
        query,
        [label],
        data,
        data.X,
        np.ones(1),
        dict(
            plot=plot, observed_populations={'promoter': 'drug'},
            observed_column='condition',
            context_column='batch',
            max_length=5,
        ),
        tmp_path,
        lambda rows: np.array([[3.0, 0.0]] * len(rows)),
    )
    unavailable = {
        v['context']: (v['n_query'], v['n_observed'], v['missing_side']) for v in m['unavailable_contexts']
    }
    assert unavailable['b'] == (1, 0, 'observed') and unavailable['d'] == (0, 1, 'query')
    assert unavailable[None] == (1, 1, None)
    assert sum(v['reason'] == 'missing_context_label' for v in m['unavailable_contexts']) == 1
    table = pd.read_csv(tmp_path / 'evaluation.tsv.gz', sep='\t')
    assert table.loc[table.status == 'unavailable', 'before'].isna().all()
    assert (tmp_path / 'distances.png').exists() == (plot and comparable)
    from types import SimpleNamespace
    from agent.application.result_reading import evaluation_views
    provenance = dict(comparable_populations=len(m['populations']))
    record = dict(resources=dict(manifest_identity=dict(provenance=provenance)))
    step = SimpleNamespace(tool_name=study.EVALUATE, verification=SimpleNamespace(artifact_authority=record))
    assert ('distances' in evaluation_views(step, {'metrics.json': {}})) == comparable
    provenance.clear()  # No evidence of labeled population comparisons.
    assert not evaluation_views(step, {'metrics.json': {}})
    if comparable:
        (row,) = m['populations']
        assert (row['context'], row['before'], row['after'], row['change']) == ('a', 3, 2, -1)
    else:
        assert m['status'] == 'no_comparable_populations' and not m['populations']
        assert len(unavailable) == 5


def test_reference_reuse_matches_ordered_effective_tokens_and_checkpoint(tmp_path, monkeypatch):
    import anndata as ad
    from agent.tools.analysis import knockout_study as s
    from agent.tools.models import knockout_figures as figures

    observed = ad.AnnData(
        ko.measurements([[1, 2], [2, 1]]),
        obs=pd.DataFrame(index=['a', 'b']),
        var=pd.DataFrame(index=['x', 'y']),
    )
    weights = np.ones(2)
    rows = ko.sentences(observed.X, weights, 4)
    observed.obsm['effective_sentence_sha256'] = s._sentence_digests(rows)
    observed.obsm['X_original'] = np.array([[1.0, 0], [0.0, 1]], np.float32)
    observed.write_h5ad(tmp_path / 'population.h5ad')
    query = observed[[1, 0]].copy()
    prov = dict(
        checkpoint_sha256='M', encoder=dict(num_attention_heads=2),
        vocabulary_sha256='V',
        frequency_origin={},
        source_sha256='different-path-and-bytes',
    )
    parent = dict(arguments={'output_dir': str(tmp_path)}, provenance=dict(prov, source_sha256='original'))
    opts = dict(
        query_kind='real', targets=['x'], scenario_mode='independent', random_repeats=0, seed=0, max_length=4
    )
    calls = []

    def infer(rows):
        calls.append(rows)
        return np.array([[len(row), 1.0] for row in rows], np.float32)

    monkeypatch.setattr(figures, 'effects', lambda *a: None)
    monkeypatch.setattr(figures, 'coverage', lambda *a: None)

    def run(sentences, checkpoint):
        return s._simulate(
            query,
            weights,
            opts,
            tmp_path,
            infer,
            parent,
            dict(prov, checkpoint_sha256=checkpoint),
            [],
            sentences,
            None,
        )

    value, m = run(rows[::-1], 'M')
    assert m['baseline_reused'] and len(calls) == 1
    np.testing.assert_array_equal(value.obsm['X_original'], observed.obsm['X_original'][::-1])
    assert not run(rows, 'M')[1]['baseline_reused']
    assert not run(rows[::-1], 'other')[1]['baseline_reused']
    prov['encoder'] = dict(num_attention_heads=4)
    assert not run(rows[::-1], 'M')[1]['baseline_reused']


def test_scientific_panels_plot_saved_values_and_reference_coordinates(tmp_path, monkeypatch):
    import anndata as ad
    from matplotlib.quiver import Quiver
    from agent.tools.models import knockout_figures as f

    plots = {}
    monkeypatch.setattr(f, 'save', lambda fig, root, name: plots.update({name: fig}))
    label = dict(scenario='My combination', embedding='edit', targets=['a', 'b'], random_repeat=0)
    ref = ad.AnnData(
        obs=pd.DataFrame({'requested': [0.0, 0.4, 1.0]}, index=['a', 'b', 'c']),
        obsm={'X_reference': np.array([[0, 0, 1], [1, 0, 1], [0, 3, 1]], dtype=np.float32)},
    )
    assert f.fit_projection(ref)
    vals = dict(X_original=np.array([[0.0, 0.0, 1.0]]), edit=np.array([[1.0, 2.0, 1.0]]))
    f.displacement(ref, vals, [label], 'Resting', 'Active', tmp_path)
    plot = plots['reference-displacement.png']
    ax = plot.axes[0]
    (quiver,) = [item for item in ax.collections if isinstance(item, Quiver)]

    def project(x):
        return (x - ref.uns['reference_pca_mean']) @ ref.uns['reference_pca_components'].T

    np.testing.assert_allclose(quiver.get_offsets(), project(vals['X_original']))
    np.testing.assert_allclose(np.c_[quiver.U, quiver.V], project(vals['edit']) - project(vals['X_original']))
    assert 'Custom' in ax.get_title() and 'Resting' in plot.axes[-1].get_ylabel()
    f.displacement(ref, {k: np.repeat(v, 200, axis=0) for k, v in vals.items()}, [label], 'A', 'B', tmp_path)
    arrows = next(c for c in plots['reference-displacement.png'].axes[0].collections if isinstance(c, Quiver))
    assert arrows.U.size == 1
    ev = pd.DataFrame(
        [
            dict(
                scenario='My combination',
                random_repeat=0,
                context='sample A',
                observed_population='drug',
                before=7.0,
                after=6.75,
                change=-0.25,
            )
        ]
    )
    plots['distances.png'] = f.distances(ev, [label])
    original, change = plots['distances.png'].axes
    np.testing.assert_array_equal(original.lines[0].get_xdata(), [7.0, 6.75])
    assert change.patches[0].get_width() == -0.25 and change.get_xlim()[0] < 0 < change.get_xlim()[1]
    assert 'sample A' in original.get_yticklabels()[0].get_text()
    coverage = pd.DataFrame(
        [
            dict(
                target='a',
                accessible_cells=2,
                effective_cells=1,
                group_accessibility_json=json.dumps({'rest': dict(accessible_fraction=0.4, mean=2.0)}),
            )
        ]
    )
    f.coverage(coverage, 4, 'state', tmp_path)
    left, groups, *_ = plots['coverage.png'].axes
    assert [patch.get_width() for patch in left.patches] == [0.5, 0.25]
    assert groups.collections[0].get_array().tolist() == [2.0]
    cells = pd.DataFrame([dict(embedding='edit', actual_deletions=0, euclidean=0.0)])
    f.effects(cells, [label], tmp_path)
    assert [text.get_text() for text in plots['effects.png'].axes[1].texts] == ['No deletions']
