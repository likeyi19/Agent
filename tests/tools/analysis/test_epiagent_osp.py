import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse
from torch.utils.data import DataLoader

from agent.tools.models import epiagent_osp as osp
from epiagent.dataset import (CellDatasetForOSP, TestCellDatasetForOSP as QueryDataset,
                              collate_fn_for_OSP, collate_fn_for_OSP_test)
from epiagent.inference import infer_reconstructed_signals
from epiagent.model import EpiAgent, EpiAgent_OSP, classifier
from epiagent.train import fine_tune_epiagent_for_OSP
from epiagent.utils import generate_adata_for_OSP, osp_response_metrics

CONFIG = dict(vocab_size=16, num_layers=1, embedding_dim=16, num_attention_heads=2,
              max_rank_embeddings=12, use_flash_attn=False)


def reference():
    obs = pd.DataFrame(dict(state=['R','S','S','R'], kind=['A','B','A','B'],
        cell_sentences=['[4]', '[5]', '[6]', '[7]']), index=['r1','s2','s1','r2'])
    values = sparse.csr_matrix((np.arange(4, dtype=np.float32)+0.25, (np.arange(4),np.arange(4))),shape=(4,12))
    return ad.AnnData(values, obs=obs, obsm={'zero':np.asarray([[1,0],[1,0],[0,1],[0,1]],dtype=float)})


def test_per_numerics_and_original_weights(tmp_path):
    torch.manual_seed(41)
    base = EpiAgent(**CONFIG).eval()
    path = tmp_path/'base.pth'
    torch.save(base.state_dict(), path)
    model = osp.load_model(path, CONFIG, 'cpu', from_backbone=True).eval()
    for name, weight in base.named_parameters():
        assert torch.equal(weight, model.get_parameter(name))
    ids = torch.tensor([[1,4,2],[1,7,2]])
    expected_input = base.cCRE_embedding(ids) + base.rank_embedding(torch.arange(ids.shape[1]))
    expected_output = base.EpiAgent_transformer(expected_input, key_padding_mask=ids != 0)
    assert torch.equal(expected_output, base(ids)['transformer_outputs'])
    assert torch.equal(model(ids)['transformer_outputs'], expected_output)
    assert torch.equal(model(ids, condition_mask=torch.zeros(2,dtype=torch.bool))['transformer_outputs'],expected_output)
    captured = []
    hook = model.EpiAgent_transformer.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().clone()))
    actual = model(ids, condition_mask=torch.tensor([False, True]), return_SD_output=True)
    hook.remove()
    expected_input[1,0] += model.per_embedding.weight[0]
    torch.testing.assert_close(expected_input, captured[0], atol=0, rtol=0)
    assert actual['predicted_signals'].shape == (2,12) and model.cCRE_embedding.num_embeddings == 16
    actual['predicted_signals'].sum().backward()
    assert model.per_embedding.weight.grad.abs().sum() > 0
    with pytest.raises(RuntimeError, match='per_embedding'):
        osp.load_model(path, CONFIG, 'cpu', from_backbone=False)


@pytest.mark.parametrize('mode,expected', [('kind',['s1','s2']), (None,['s2','s1'])])
def test_exact_ot_three_groups(mode,expected):
    data = reference()
    match = generate_adata_for_OSP(data,'zero','state','R','S',mode)
    assert match.var_names.equals(data.var_names)
    rows = match.obs
    assert list(rows.original_cell_id) == ['s2','s1','r1','r2','r1','r2']
    assert list(rows.matched_cell_id[-2:]) == expected
    np.testing.assert_allclose(rows.matching_distance[-2:], 0 if mode is None else 1)
    np.testing.assert_allclose(rows.transport_mass[-2:], 0.5 if mode is None else 1)
    dataset = CellDatasetForOSP(match,rows.cell_sentences, rows.predicted_cell_indices,rows.state,
        rows.label_for_classification,['R','S'],num_cCRE=12)
    for i,(inp,signal,label,tokens,accessible,per) in enumerate(dataset):
        row = rows.iloc[i]
        assert inp.tolist() == [1, *json.loads(data.obs.at[row.original_cell_id,'cell_sentences']),2]
        np.testing.assert_array_equal(signal,data[row.matched_cell_id].X.toarray().ravel())
        assert tokens[accessible == 1].tolist() == json.loads(data.obs.at[row.matched_cell_id,'cell_sentences'])
        assert len(tokens) == 2 and per == (i >= 4) and label.item() == int(i in (2,3))
    with pytest.raises(ValueError,match='stimulated OT target'):
        generate_adata_for_OSP(data[[0,1,3]], 'zero','state','R','S','kind')


def test_training_and_reload(tmp_path):
    torch.manual_seed(18)
    np.random.seed(18)
    match = generate_adata_for_OSP(reference(), 'zero','state','R','S','kind')
    rows = match.obs
    ds = CellDatasetForOSP(match, rows.cell_sentences,rows.predicted_cell_indices,rows.state,
        rows.label_for_classification,['R','S'],num_cCRE=12)
    model, head = EpiAgent_OSP(**CONFIG), classifier(16,2)
    before = model.per_embedding.weight.detach().clone()
    loader = DataLoader(ds, batch_size=3, collate_fn=collate_fn_for_OSP)
    fine_tune_epiagent_for_OSP(model,head,loader,device='cpu',save_dir=tmp_path,num_steps=3,
                               warmup_steps=1,is_logging=False)
    assert model.training_observations == dict(executed_iterations=3, optimizer_updates=3, amp_skipped_updates=0)
    assert not torch.equal(before, model.per_embedding.weight)
    saved_head = classifier(16,2)
    saved_head.load_state_dict(torch.load(tmp_path/'classifier.pth', weights_only=True))
    for a,b in zip(saved_head.parameters(),head.parameters()):
        assert torch.equal(a,b)
    for row in json.loads((tmp_path/'training_metrics.json').read_text())['losses']:
        assert row['total'] == pytest.approx(row['cca'] + row['sr'] + 0.01*row['classification'])
    restored = osp.load_model(tmp_path/'model.pth',CONFIG,'cpu',from_backbone=False)
    query = QueryDataset([[4],[7]],['R','R'],['R','S'],num_cCRE=12)
    loader = DataLoader(query, batch_size=2, collate_fn=collate_fn_for_OSP_test)
    expected = model.eval()(next(iter(loader))[0],condition_mask=torch.ones(2,dtype=torch.bool),
                            return_SD_output=True)['predicted_signals']
    np.testing.assert_array_equal(infer_reconstructed_signals(restored,'cpu',loader,False)['predicted_signals'],
                                  expected.detach())
    with pytest.raises(ValueError):
        QueryDataset([[4]],['S'],['R','S'])


def test_held_out_metrics_exact_shift():
    rng = np.random.default_rng(51)
    truth = rng.random((3,5000))
    pred = truth[::-1]+0.25
    means = truth.mean(axis=0)
    rest = means + np.repeat([-1,1],2500)
    metrics, features = osp_response_metrics(pred.mean(axis=0),rest,means,pred,sparse.csr_matrix(truth),
                                             np.arange(5000),np.linspace(1,-1,5000))
    assert metrics['r2_all'] == pytest.approx(1)
    assert metrics['r2_top1000'] == pytest.approx(1)
    assert metrics['wasserstein_top1000'] == pytest.approx(np.sqrt(1000)*0.25)
    assert metrics['direction_accuracy']['2000'] == dict(up=1.,down=1.)
    assert features.top1000.sum() == 1000


def test_conditioned_prediction_and_unconditioned_native_representation():
    query = QueryDataset([[4, 7, 9]], num_cCRE=12, max_length=4, is_random=False)
    assert query[0][0].tolist() == [1, 4, 7, 2]
    model = EpiAgent_OSP(**CONFIG).eval()
    tokens = torch.tensor([[1, 4, 2]])
    plain = infer_reconstructed_signals(model, 'cpu', [tokens])
    mask_off = infer_reconstructed_signals(model, 'cpu', [(tokens, torch.tensor([False]))])
    masked = infer_reconstructed_signals(model, 'cpu', [(tokens, torch.tensor([True]))])
    np.testing.assert_array_equal(plain['cell_embeddings'], mask_off['cell_embeddings'])
    assert not np.array_equal(plain['cell_embeddings'], masked['cell_embeddings'])


def test_global_without_annotations_and_stimulated_only_type():
    data = reference()
    del data.obs['kind']
    assert generate_adata_for_OSP(data, 'zero','state','R','S',None).uns['osp_matching_mode'] == 'global'
    extra = data[['s2']].copy()
    extra.obs_names = ['s3']
    extra.obs['kind'] = 'C'
    data = ad.concat([reference(), extra])
    for extra_type in ['C', None]:
        data.obs.loc['s3', 'kind'] = extra_type
        match = generate_adata_for_OSP(data, 'zero','state','R','S','kind')
        assert list(match.obs.original_cell_id).count('s3') == 1
        assert 's3' not in set(match.obs.loc[match.obs.per_enabled, 'matched_cell_id'])


def test_backbone_and_accepted_weights_are_distinct(tmp_path):
    state = EpiAgent(**CONFIG).state_dict()
    path = tmp_path/'backbone.pth'
    state.pop('criterion_SR.pos_weight')
    torch.save(state, path)
    assert isinstance(osp.load_model(path, CONFIG, 'cpu', from_backbone=True).criterion_SR, torch.nn.MSELoss)
    for incompatible in [dict(state, **{'batch_embedding.weight':torch.zeros(2,16)}),
                         {k:v for k,v in state.items() if k!='signal_decoder.weight'}]:
        torch.save(incompatible, path)
        with pytest.raises((ValueError, RuntimeError)):
            osp.load_model(path, CONFIG, 'cpu', from_backbone=True)
        with pytest.raises(RuntimeError):
            osp.load_model(path, CONFIG, 'cpu', from_backbone=False)


def test_external_tfidf_provenance_and_range():
    bindings = {'frequency': {'sha256':'freq'}, 'vocabulary': {'sha256':'vocab'}}
    data = reference()
    data.obs['cell_sentences'] = ['[4]','[5]','[6]','[7]']
    def prepare():
        provenance = dict(preparation='ordered_native_tfidf')
        osp._signals(data, None, dict(max_length=2), provenance, bindings)
        return provenance
    assert prepare()['tfidf_frequency_usage'] == 'precomputed_input_frequency_unverified'
    data.uns['frequency_sha256'] = 'freq'
    assert prepare()['tfidf_frequency_usage'] == 'declared_frequency_matches_managed_identity'
    data.uns['preprocessing'] = 'log1p'
    with pytest.raises(ValueError, match='differs'):
        prepare()
    data.uns.clear()
    data.X.data[0] = -1
    with pytest.raises(ValueError, match='finite nonnegative'):
        prepare()


def test_native_dataset_export_and_loader(tmp_path):
    from agent.tools.analysis.native_callable_worker import preserve
    from agent.tools.analysis.native_model_objects import build_loader

    matched = generate_adata_for_OSP(reference(), 'zero', 'state', 'R', 'S', 'kind')
    rows = matched.obs
    training = CellDatasetForOSP(matched, rows.cell_sentences, rows.predicted_cell_indices,
        rows.state, rows.label_for_classification, ['R', 'S'], num_cCRE=12)
    query = QueryDataset([[4], [7]], ['R', 'R'], ['R', 'S'], num_cCRE=12)
    for index, dataset in enumerate((training, query)):
        descriptor = preserve(dataset, tmp_path, f'dataset-{index}')
        import json
        assert len(json.loads((tmp_path/descriptor['file']).read_text())['cell_sentences']) == len(dataset)
        cells = matched if index == 0 else ad.AnnData(obs=pd.DataFrame(
            dict(cell_sentences=['[4]','[7]'], state=['R','R']), index=['a','b']))
        loader = build_loader(cells, package='epiagent', batch_size=len(dataset),
            dataset=type(dataset).__name__, sentence_key='cell_sentences', condition_column='state',
            dataset_kwargs=dict(perturbation_labels=['R','S'],num_cCRE=12))
        batch = next(iter(loader))
        assert batch[-1].tolist() == ([False] * 4 + [True, True] if index == 0 else [True, True])
        if index == 0:
            np.testing.assert_array_equal(batch[1], matched.X.toarray())
