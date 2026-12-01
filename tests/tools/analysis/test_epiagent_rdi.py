import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def reference():
    obs = pd.DataFrame({'study':['B']*3 + ['A']*4,
                        'cell_sentences':[json.dumps([4+i]) for i in range(7)]},
                       index=[f'cell-{i}' for i in range(7)])
    values = sparse.diags(np.arange(1,8), format='csr', dtype=np.float32)
    return ad.AnnData(values, obs=obs, obsm={'latent':np.random.default_rng(13).normal(size=(7,4))})


def test_ot_lineage_and_targets_match_direct_native_cost():
    import ot
    import torch
    from sklearn.mixture import GaussianMixture
    from epiagent.utils import generate_adata_for_RDI
    from epiagent.dataset import CellDatasetForRDI
    data = reference()
    raw = data.copy()
    training = generate_adata_for_RDI(data,'latent','study')
    first, second = data.obsm['latent'][:3], data.obsm['latent'][3:]
    cost = ot.dist(first, second, metric='cosine')
    plan = ot.emd(torch.ones(3)/3, torch.ones(4)/4, torch.tensor(cost,dtype=torch.float32), numItermax=2000000)
    matches = plan.argmax(1).numpy()
    distances = cost[np.arange(3),matches].reshape(-1,1)
    gmm = GaussianMixture(n_components=2,random_state=0).fit(distances)
    chosen = np.flatnonzero(gmm.predict(distances) == gmm.means_.argmin())
    selected = training.obs.query("source == 'simulated data'")
    assert list(zip(selected.original_cell_id,selected.matched_cell_id)) == [
        (data.obs_names[a],data.obs_names[b]) for a,b in
        [*((i,3+matches[i]) for i in chosen), *((3+matches[i],i) for i in chosen)]]
    assert training.obs_names.is_unique and list(training.obs_names[:7]) == list(data.obs_names)
    for row in selected.itertuples():
        assert row.study == data.obs.loc[row.matched_cell_id,'study']
        assert row.cell_sentences == data.obs.loc[row.matched_cell_id,'cell_sentences']
        assert row.predicted_cell_sentences == data.obs.loc[row.original_cell_id,'cell_sentences']
    ds = CellDatasetForRDI(training,training.obs.cell_sentences,training.obs.predicted_cell_sentences,
                           num_cCRE=7,batch_ids=[0]*len(training))
    for i,row in enumerate(training.obs.itertuples()):
        np.testing.assert_array_equal(ds[i][1],(data[row.original_cell_id].X.toarray()>0).ravel())
    np.testing.assert_array_equal(data.X.toarray(),raw.X.toarray())
    pd.testing.assert_frame_equal(data.obs,raw.obs)
    np.testing.assert_array_equal(training.X[:7].toarray(),raw.X.toarray())


@pytest.mark.parametrize('bad', ['missing','singleton','zeros','infinite','one_batch'])
def test_matching_rejects_invalid_reference(bad):
    from epiagent.utils import generate_adata_for_RDI
    data = reference()
    if bad == 'missing':
        del data.obsm['latent']
    elif bad == 'singleton':
        data.obs.iloc[0,0] = 'C'
    elif bad == 'one_batch':
        data.obs['study'] = 'A'
    else:
        data.obsm['latent'][0] = 0 if bad == 'zeros' else np.inf
    with pytest.raises(ValueError):
        generate_adata_for_RDI(data,'latent','study')


def test_random_sentence_sampling_preserves_full_target():
    from epiagent.dataset import CellDatasetForRDI
    data = ad.AnnData(sparse.csr_matrix([[2,3,4,5,6,7,0]]))
    ds = CellDatasetForRDI(data,[list(range(4,10))],[list(range(4,10))],
                           max_length=4,num_cCRE=7,batch_ids=[0],is_random=True)
    np.random.seed(117)
    first = ds[0]
    np.random.seed(117)
    second = ds[0]
    for a,b in zip(first,second):
        np.testing.assert_array_equal(a,b)
    assert len(first[0]) == 4 and len(first[3]) == 12
    np.testing.assert_array_equal(first[1],[1,1,1,1,1,1,0])


def test_trainer_crosses_epoch_boundary_and_counts_each_optimizer(tmp_path):
    import torch
    from torch.utils.data import DataLoader
    from epiagent.dataset import CellDatasetForRDI, collate_fn_for_RDI
    from epiagent.model import classifier
    from epiagent.train import fine_tune_epiagent_for_RDI

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token = torch.nn.Embedding(12, 8)

        def forward(self, input_ids, batch_ids, **kwargs):
            features = self.token(input_ids)
            result = dict(transformer_outputs=features)
            if kwargs.get('calculate_cca_loss'):
                result.update(cca_loss=features.square().mean(), sr_loss=features.abs().mean())
            return result

    data = reference()
    ds = CellDatasetForRDI(data,data.obs.cell_sentences,data.obs.cell_sentences,
                           num_cCRE=7,batch_ids=[0,0,0,1,1,1,1])
    loader = DataLoader(ds,batch_size=4,collate_fn=collate_fn_for_RDI)
    model = Encoder()
    head = classifier(8,2)
    fine_tune_epiagent_for_RDI(model,head,loader,num_steps=3,device='cpu',save_dir=tmp_path,
                               warmup_steps=1,is_logging=False)
    assert model.training_observations == dict(executed_iterations=3, optimizer_updates=3,
        classifier_optimizer_updates=3, amp_skipped_updates=0, classifier_amp_skipped_updates=0)


def test_unlabeled_reference_evaluation(tmp_path):
    from agent.tools.analysis.clustering_evaluation import reference_integration_evaluation
    data = reference()
    del data.obs['cell_sentences']
    keys = ('zero','rdi','pca')
    for key in keys[:2]:
        data.obsm[key] = data.obsm['latent']
    summary = reference_integration_evaluation(data,data,keys,'study',None,tmp_path,0)
    for result in summary['representations'].values():
        assert 'nmi' not in result and 'ari' not in result
        assert 'unavailable' in result['batch_metrics']['kBET']
    assert (tmp_path/'rdi-batch.png').is_file()


def test_missing_default_batch_column_requests_the_source_field():
    from types import SimpleNamespace
    from agent.tools.analysis.cell_representation import _prepare_measurement
    from agent.orchestration.scientific_inputs import ScientificInputRequired
    context = SimpleNamespace(properties=lambda *args: {'measurement.X':'native_tfidf', 'obs.dataset':False})
    with pytest.raises(ScientificInputRequired) as exc:
        _prepare_measurement({}, context, {'model_resource_id':'selected'}, rdi=True)
    assert exc.value.requirements[0].argument == 'batch_label'
    assert exc.value.bindings['model_resource_id'] == 'selected'


def test_three_batch_lineage_uses_model_indices_with_native_match_direction():
    from epiagent.utils import generate_adata_for_RDI

    data = reference()
    data.obs['study'] = ['C', 'C', 'A', 'A', 'A', 'B', 'B']
    training = generate_adata_for_RDI(data, 'latent', 'study')
    rows = training.obs.query("source == 'simulated data'")
    # C is processed before B for the equal-size pair; A is the largest batch.
    assert set(rows.batch_pair) == {'2/0', '2/1', '1/0'}
    classes = ['A', 'B', 'C']
    for row in rows.itertuples():
        first, second = (classes[int(i)] for i in row.batch_pair.split('/'))
        original, counterpart = (first, second) if row.Index.endswith('/A') else (second, first)
        assert row.original_batch == data.obs.at[row.original_cell_id, 'study'] == original
        assert row.study == data.obs.at[row.matched_cell_id, 'study'] == counterpart


def test_pinned_rdi_metric_fields_have_representation_meanings():
    from agent.application.dialogue_evidence import field_semantics
    from agent.orchestration import build_default_tool_registry

    registry = build_default_tool_registry()
    for key, meaning in [('X_epiagent_zero_shot', 'pretrained EpiAgent'),
                         ('X_epiagent_rdi', 'fine-tuned EpiAgent_BC'),
                         ('X_epiagent_rdi_pca', 'Independent PCA baseline')]:
        for metric in ('nmi', 'ari', 'ilisi_graph'):
            semantics = field_semantics(registry, 'integrate_reference_data', f'integration_metrics.{key}.{metric}')
            assert meaning in semantics['description']


@pytest.mark.parametrize('precomputed', [True, False])
def test_rdi_frequency_usage_tracks_actual_preprocessing(tmp_path, monkeypatch, precomputed):
    from agent.tools.models import epiagent_rdi

    data = reference()
    path = tmp_path / 'source.h5ad'
    data.write_h5ad(path)
    frequency = tmp_path / 'frequency.npy'
    if not precomputed:
        from functools import partial
        from epiagent import tokenization
        monkeypatch.setattr(tokenization, 'tokenization', partial(tokenization.tokenization, num_cCREs=data.n_vars))
        np.save(frequency, np.ones(data.n_vars))
    provenance = {'preparation': 'ordered_native_tfidf' if precomputed else 'aligned_ccre_counts'}

    class Prepared(Exception):
        pass

    def stop_before_model(*args, **kwargs):
        raise Prepared

    monkeypatch.setattr(epiagent_rdi, 'load_model', stop_before_model)
    options = dict(batch_label='study', label_column=None, max_length=12, device='cpu', input_path=path)
    with pytest.raises(Prepared):
        epiagent_rdi.integrate(data, None, frequency, tmp_path, options, provenance, {})
    expected = 'precomputed_input_frequency_unverified' if precomputed else 'applied_managed_frequency'
    assert provenance['tfidf_frequency_usage'] == expected
