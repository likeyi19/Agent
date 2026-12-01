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
    signal = np.vstack([baseline + 1, baseline - 3])
    epiagent_pt.summarize_query(signal, sparse.csr_matrix(baseline), ['x', 'y'], ['A', 'B'],
        dict(hgnc={'A':'HGNC:1', 'B':'HGNC:2'}), obs, 'batch' if grouped else None, tmp_path)
    rows = pd.read_csv(tmp_path/'changes.tsv.gz', sep='\t')
    for (key, gene), sub in rows.groupby(['context', 'target_gene']):
        np.testing.assert_equal(sub.measured_control_mean.to_numpy(), baseline[key] if grouped else baseline.mean(axis=0))
        np.testing.assert_equal(sub.predicted_change.to_numpy(), 1 if gene == 'A' else -3)
    for ax in figures.values():
        edges = [artist.get_data().edges for artist in ax.patches]
        assert len(edges) == (4 if grouped else 2)
        assert all(np.array_equal(e, edges[0]) for e in edges)
        assert all(artist.get_data().values.sum() == 2 for artist in ax.patches)
