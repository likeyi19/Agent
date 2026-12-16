import numpy as np
import pytest
import torch
from scipy import sparse

from agent.tools.models import epiagent_pt
from epiagent.dataset import TrainCellDatasetForPT
from epiagent.model import EpiAgent
from epiagent.utils import perturbation_go_graph


def test_graph_uses_strict_jaccard_threshold_and_weighted_incoming_neighbors():
    terms = [{'a', 'b'}, {'b', 'c'}, set('abcdefghij'), {'j'}]
    edges, weights = perturbation_go_graph(terms)
    incoming = dict(zip(zip(*edges), weights))
    assert incoming[0, 1] == pytest.approx(1 / 3)
    assert (2, 3) not in incoming
    assert [incoming[i, i] for i in range(4)] == [1.] * 4
    edges, _ = perturbation_go_graph(terms, k=0)
    assert edges == [list(range(4))] * 2


def test_sparse_examples_select_both_targets_from_matched_cell():
    x = sparse.csr_matrix([[1., 0., 0., 0., 0., 0.], [0., .5, .7, 0., 0., 0.]])
    ds = TrainCellDatasetForPT(x, [[4], [6, 5]], [(0, 0, -1), (1, 1, -1), (0, 1, 0)],
                               [2, 1], max_length=4)
    src, signal, ids, labels, gene = ds[2]
    assert src.tolist() == [1, 4, 2] and gene == 0
    assert ids[labels.bool()].tolist() == [6, 5]
    assert len(ids[~labels.bool()]) == 2 and not {5, 6}.intersection(ids[~labels.bool()].tolist())
    np.testing.assert_allclose(signal, [.7, .5])
    assert len(ds) == 3 and ds.target_signals.shape == (2, 2)


def test_additive_condition_and_exact_restoration(monkeypatch, tmp_path):
    arch = dict(vocab_size=16, num_layers=1, embedding_dim=16, num_attention_heads=2,
                max_rank_embeddings=12, use_flash_attn=False)
    monkeypatch.setattr(epiagent_pt, 'ARCHITECTURE', arch)
    graph = dict(genes=['A','B'], edge_index=[[0,1],[0,1]], edge_weight=[1.,1.])
    base = EpiAgent(**arch).eval()
    path = tmp_path/'base.pth'
    torch.save(base.state_dict(), path)
    model = epiagent_pt.load_model(path, graph, 3, 'cpu', from_backbone=True).eval()
    ids = torch.tensor([[1,4,2],[1,7,2]])
    assert torch.equal(base(ids)['transformer_outputs'], model(ids)['transformer_outputs'])
    captures = []
    handle = model.EpiAgent_transformer.register_forward_pre_hook(lambda _, args: captures.append(args[0].detach().clone()))
    outputs = model(ids, perturbation_ids=torch.tensor([-1, 1]), return_SD_output=True)
    handle.remove()
    expected = base.cCRE_embedding(ids) + base.rank_embedding(torch.arange(ids.shape[1]))
    expected[1, 0] += model.gene_representations()[1]
    torch.testing.assert_close(captures[0], expected, rtol=0, atol=0)
    assert outputs['predicted_signals'].shape == (2,3)
    path = tmp_path/'pt.pth'
    torch.save(model.state_dict(), path)
    restored = epiagent_pt.load_model(path, graph, 3, 'cpu', from_backbone=False).eval()
    torch.testing.assert_close(restored(ids, perturbation_ids=torch.tensor([-1,1]), return_SD_output=True)['predicted_signals'],
                               outputs['predicted_signals'], atol=0, rtol=0)
    with pytest.raises(ValueError, match='topology'):
        epiagent_pt.load_model(path, dict(graph, edge_weight=[1.,.5]), 3, 'cpu', from_backbone=False)


def test_exact_gene_lists_from_conversation_and_forms():
    from agent.tools.analysis.cell_representation import selected_genes
    for operand in ('["A","B"]', 'A, B', ['A','B']):
        assert selected_genes(operand) == ['A','B']
    for operand in ([], ['A','A'], '[3]', {'A': 1}):
        with pytest.raises(ValueError):
            selected_genes(operand)


def test_preparation_keeps_measured_counts_and_model_roles(tmp_path, monkeypatch):
    import anndata as ad
    import pandas as pd
    from agent.tools._file_identity import file_sha256
    from agent.tools.analysis.cell_representation import model_gene_choices, reference_gene_choices

    from agent.tools.analysis import perturbation_panel as panel
    from agent.tools.analysis.unified_annotation import Gene, Vocabulary
    vocab = Vocabulary([Gene('HGNC:1', 'A', aliases=('old-A',)), Gene('HGNC:2', 'B')])
    monkeypatch.setattr(panel, 'vocabulary', lambda: vocab)
    ref = ad.AnnData(obs=pd.DataFrame({'condition': ['R', 'HGNC:2', 'A', 'B', 'old-A']}, index=list('vwxyz')))
    path = tmp_path/'reference.h5ad'
    ref.write_h5ad(path)
    assert reference_gene_choices(path, file_sha256(path), 'condition', 'R') == [
        dict(value='A', label='A · HGNC:1 (2)'), dict(value='B', label='B · HGNC:2 (2)')]
    graph = dict(genes=['A','B'], hgnc={'A':'HGNC:1', 'B':'HGNC:2'})
    assert model_gene_choices(dict(graph=graph, supervised=['B'])) == [
        dict(value='A', label='A · HGNC:1 (held out)'), dict(value='B', label='B · HGNC:2 (supervised)')]


@pytest.mark.parametrize('grouped', [True, False])
def test_query_summaries_use_measured_controls_and_shared_edges(tmp_path, monkeypatch, grouped):
    import pandas as pd
    from agent.tools.models import scientific_figures
    figures = {}
    monkeypatch.setattr(scientific_figures, 'save', lambda fig, root, name: figures.update({name:fig.axes[0]}))
    obs = pd.DataFrame(dict(batch=[0, 1], cell_line=['X', 'Y']))
    baseline = np.array([[1., 3.], [2., 4.]])
    codes, groups = pd.factorize(obs.batch if grouped else np.array(['pooled', 'pooled']))
    totals = np.zeros((len(groups), 2, 2, 2))
    for cell, group in enumerate(codes):
        totals[group, 0, 0] += baseline[cell] + 1
        totals[group, 1, 0] += baseline[cell] - 3
    epiagent_pt.summarize_query(totals, sparse.csr_matrix(baseline), ['x', 'y'], ['A', 'B'],
        dict(hgnc={'A':'HGNC:1', 'B':'HGNC:2'}), codes, groups, 'batch' if grouped else None, tmp_path)
    rows = pd.read_csv(tmp_path/'changes.tsv.gz', sep='\t')
    for (key, gene), sub in rows.groupby(['context', 'target_gene']):
        np.testing.assert_equal(sub.measured_control_mean.to_numpy(), baseline[key] if grouped else baseline.mean(axis=0))
        np.testing.assert_equal(sub.predicted_change.to_numpy(), 1 if gene == 'A' else -3)
    summary = pd.read_csv(tmp_path/'change-summary.tsv',sep='\t')
    assert summary.positive.tolist()==[2,0]*(2 if grouped else 1)
    assert summary.negative.tolist()==[0,2]*(2 if grouped else 1)
    assert summary.zero.sum()==0
    assert "response-overview.png" in figures
    for name in ("pt-signal.png", "pt-change.png"):
        ax = figures[name]
        edges = [artist.get_data().edges for artist in ax.patches]
        assert len(edges) == (4 if grouped else 2)
        assert all(np.array_equal(e, edges[0]) for e in edges)
        assert all(artist.get_data().values.sum() == 2 for artist in ax.patches)


def test_decoder_scale_and_stable_extremes():
    from types import SimpleNamespace
    from agent.tools.models.response_summary import verify_scale, extremes
    keys=dict(frequency_sha256='f', vocabulary_sha256='v')
    bindings=dict(frequency=dict(sha256='f'), vocabulary=dict(sha256='v'))
    measured=SimpleNamespace(uns={})
    declared=dict(preparation='ordered_native_tfidf')
    assert not verify_scale(measured,declared,keys,bindings)
    assert declared.pop('baseline_unavailable') == 'missing_external_tfidf_frequency'
    with pytest.raises(ValueError,match='frequency'):
        verify_scale(measured, dict(declared, supplied_preprocessing_identity={'frequency_sha256':'wrong'}), keys, bindings)
    with pytest.raises(ValueError,match='resources'):
        verify_scale(measured,{},dict(keys,vocabulary_sha256='other'),bindings)
    declared['supplied_preprocessing_identity']=keys
    verify_scale(measured,declared,keys,bindings)
    rows=extremes(list('abcde'),np.array([2.,0.,2.,-1.,1.]),np.ones(5),'Y',None,3)
    assert [r['ccre'] for r in rows]==list('acdb')
    assert [r['predicted_change'] for r in rows]==[1,1,-2,-1]


def test_pt_feature_modes_preserve_axis_and_defaults():
    import inspect
    import anndata as ad
    from agent.tools.analysis.cell_representation import train_pt_model
    from agent.tools.models.epiagent_pt import imputation_features
    sig=inspect.signature(train_pt_model)
    assert sig.parameters['feature_mode'].default=='top' and sig.parameters['top_n'].default==50000
    data=ad.AnnData(sparse.csr_matrix([[0.,2.,2.,0.],[1.,0.,0.,3.]]))
    data.var_names=list('abcd')
    for mode,k,features,expected in [('all',50000,None,[0,1,2,3]),('top',2,None,[3,1]),
                                   ('explicit',50000,['c','a'],[2,0])]:
        idx=imputation_features(data,mode,k,features)
        np.testing.assert_array_equal(idx,expected)
        assert data.var_names[idx].tolist()==[data.var_names[i] for i in expected]
    for mode,k,features in [('top',5,None),('explicit',0,['a','a']),('explicit',0,['unknown'])]:
        with pytest.raises(ValueError):
            imputation_features(data,mode,k,features)


@pytest.mark.parametrize('distinct,groups', [(0, 1), (1, 1), (5, 10), (24, 6), (28, 30)])
def test_shared_response_preview_labels_actual_features(tmp_path, monkeypatch, distinct, groups):
    from agent.tools.models import scientific_figures, response_summary
    axis = [f'feature-{i}' for i in range(32)]
    rows, summaries, series = [], [], []
    for index in range(groups):
        label = f'group-{index}'
        delta = np.zeros(len(axis))
        for k in range(min(distinct, 4)):
            delta[(4 * index + k) % distinct] = (2, 1, -1, -2)[k]
        series.append((label, delta))
        rows.extend(response_summary.extremes(axis, delta, np.zeros_like(delta), label, 'test', 3))
        summaries.append(response_summary.describe_change(label, 'test', 3, delta))
    figures = []
    monkeypatch.setattr(scientific_figures, 'save', lambda fig, *_: figures.append(fig))
    response_summary.overview(tmp_path, axis, rows, series, summaries, title='Changes')
    heatmap = figures[0].axes[0]
    title = heatmap.get_title()
    assert len(heatmap.get_yticklabels()) == (min(24, distinct) or 2)
    assert len(heatmap.get_xticklabels()) == min(24, groups)
    if distinct:
        assert f'{min(24, distinct)}' in title and 'top two per sign' in title
        assert ('First 24 of 28' in title) == (distinct > 24)
    else:
        assert 'no nonzero changes' in title and 'decoder order' in title and 'top two' not in title
    assert ('first 24 of 30 groups' in title) == (groups > 24)
    assert len((tmp_path / 'change-summary.tsv').read_text().splitlines()) == groups + 1
