"""Exercise native sampling through Agent's actual Dataset construction paths."""
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
import torch
from scipy import sparse

from agent.tools.models import cell_prediction, epiagent, epizoo


@pytest.fixture
def observations():
    # The first sentence is longer than the token budget. Both reconstruction
    # rows retain all 40 signals, including fractional values outside the sample.
    sentences = [list(range(4, 40)), [4, 6, 8]]
    signals = np.zeros((2, 40), dtype=np.float32)
    for i, sentence in enumerate(sentences):
        signals[i, np.array(sentence) - 4] = np.arange(1, len(sentence)+1) / 7
    return ad.AnnData(sparse.csr_matrix(signals)), sentences, signals


def assert_sampling(dataset, sentences, token, *, signal=None, expected_signals=None):
    state = np.random.get_state()
    try:
        samples = []
        for seed in (11, 11, 82):
            np.random.seed(seed)
            row = dataset[0]
            values = token(row).numpy()
            assert values.shape == (9,)
            assert tuple(values[[0, -1]]) == (1, 2)
            assert set(values[1:-1]) <= set(sentences[0])
            assert np.all(np.diff(values[1:-1]) > 0)
            samples.append(values)
            np.testing.assert_array_equal(token(dataset[1]), [1, *sentences[1], 2])
            if signal:
                np.testing.assert_array_equal(signal(row), expected_signals[0])
                np.testing.assert_array_equal(signal(dataset[1]), expected_signals[1])
        np.testing.assert_array_equal(samples[0], samples[1])
        assert not np.array_equal(samples[0], samples[2])
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize('operation', ['embedding', 'classifier', 'reconstruction'])
def test_epiagent_managed_inference_samples_native_tokens(monkeypatch, observations, operation):
    from epiagent import dataset, inference

    # A constructor with a false default catches accidental reliance on defaults.
    native = dataset.CellDataset
    def construct(sentences, *, max_length, is_random=False):
        assert is_random is True
        return native(sentences, max_length=max_length, is_random=is_random)
    monkeypatch.setattr(dataset, 'CellDataset', construct)
    _, sentences, _ = observations
    opts = dict(max_length=9, device='cpu', batch_size=2)
    if operation == 'embedding':
        monkeypatch.setattr(inference, 'infer_cell_embeddings', lambda m, d, loader: loader)
        loader = epiagent.embed(None, sentences, **opts)
    elif operation == 'classifier':
        monkeypatch.setattr(inference, 'infer_cell_types', lambda m, d, loader, **kw: loader)
        loader = epiagent.classify(None, sentences, **opts)
    else:
        loader = cell_prediction.inference_loader('epiagent', sentences, 'human', 9, 2)
    assert_sampling(loader.dataset, sentences, lambda row: row)


@pytest.mark.parametrize(('continuous', 'scheduler', 'expected_scheduler'), [
    (False, {}, None),
    (True, {}, 'NoamLR'),
    (True, {'scheduler': 'LambdaLR'}, 'LambdaLR'),
])
def test_epiagent_managed_ufe_and_di_sample_tokens(
    monkeypatch, tmp_path, observations, continuous, scheduler, expected_scheduler,
):
    from epiagent import dataset, train
    data, sentences, signals = observations
    name = 'CellDatasetForDI' if continuous else 'CellDatasetForUFE'
    native = getattr(dataset, name)
    def construct(data, sentences, *, is_random=False, **kwargs):
        assert is_random is True
        return native(data, sentences, num_cCRE=40, is_random=is_random, **kwargs)
    monkeypatch.setattr(dataset, name, construct)
    def capture(model, loader, **kwargs):
        assert kwargs.get('scheduler') == expected_scheduler
        assert_sampling(loader.dataset, sentences, lambda row: row[0],
                        signal=(lambda row: row[1]) if continuous else None,
                        expected_signals=signals)
        return model
    monkeypatch.setattr(train, 'fine_tune_epiagent_for_UFE', capture)
    model = torch.nn.Linear(1, 1)
    model.criterion_CCA = torch.nn.BCEWithLogitsLoss()
    epiagent.fine_tune(model, data, sentences, tmp_path, steps=1, device='cpu',
                      batch_size=2, max_length=9, continuous=continuous, **scheduler)


@pytest.mark.parametrize('method', ['epiagent','epizoo'])
def test_supervised_training_samples_native_tokens(monkeypatch, tmp_path, observations, method):
    from epiagent import dataset as epiagent_data, train
    from epizoo.data import datasets as epizoo_data
    from epizoo.train import annotation

    _, sentences, _ = observations
    model = torch.nn.Linear(1, 1)
    if method == 'epiagent':
        native = epiagent_data.CellDatasetForSCA
        def construct(*args, is_random=False, **kwargs):
            assert is_random is True
            return native(*args, is_random=is_random, **kwargs)
        def fit(model, train_dataloader, *, num_steps, device, save_dir, optimizer_fused):
            assert_sampling(train_dataloader.dataset, sentences, lambda row: row[0])
            return model
        monkeypatch.setattr(epiagent_data, 'CellDatasetForSCA', construct)
        monkeypatch.setattr(train, 'fine_tune_epiagent_for_SCA', fit)
    else:
        native = epizoo_data.CellDatasetAnno
        def construct(*args, random_sample=False, **kwargs):
            assert random_sample is True
            return native(*args, random_sample=random_sample, **kwargs)
        def trainer(model, loader, *, cfg, val_loader):
            for dataset in (loader.dataset, val_loader.dataset):
                assert_sampling(dataset, sentences, lambda row: row[0])
            return SimpleNamespace(cfg=cfg, save_checkpoint=lambda name: None, optimizer=torch.optim.AdamW(model.parameters()),
                                   device=torch.device('cpu'), global_step=1, train=lambda: model)
        monkeypatch.setattr(epizoo_data, 'CellDatasetAnno', construct)
        monkeypatch.setattr(annotation, 'EpiZooAnnotationTrainer', trainer)
    cell_prediction.train_classifier(method, model, sentences, [0, 1], tmp_path,
        max_length=9, batch_size=2, device='cpu', steps=1, validation=(sentences,[0, 1]))


@pytest.mark.parametrize('continuous', [False, True])
def test_epizoo_managed_ufe_and_di_sample_tokens(monkeypatch, tmp_path, observations, continuous):
    from epizoo.data import datasets
    from epizoo.train.finetune import LoRAConfig

    data, sentences, signals = observations
    name = 'CellDatasetDI' if continuous else 'CellDataset'
    native = getattr(datasets, name)
    def construct(*args, random_sample=False, **kwargs):
        assert random_sample is True
        return native(*args, random_sample=random_sample, **kwargs)
    monkeypatch.setattr(datasets, name, construct)
    monkeypatch.setattr(epizoo, 'prepare_sentences', lambda *a, **k: (sentences, data))
    def make_trainer(model, loader, cfg, lora):
        assert_sampling(loader.dataset, sentences, lambda row: row['input_ids'],
                        signal=(lambda row: row['signal']) if continuous else None,
                        expected_signals=signals)
        return SimpleNamespace(model=model, cfg=cfg, optimizer=torch.optim.AdamW(model.parameters()),
            device=torch.device('cpu'), train=lambda: None, global_step=1, optimizer_updates=1,
            save_checkpoint=lambda name: None)
    monkeypatch.setattr(epizoo, 'build_trainer', make_trainer)
    model = torch.nn.Linear(1, 1)
    model.cfg = SimpleNamespace(human_vocab_size=40, mouse_vocab_size=40)
    epizoo.fine_tune(model, data, 'human', None, tmp_path, steps=1, device='cpu',
                   batch_size=2, max_length=9, lora=LoRAConfig(), continuous=continuous)


def test_epizoo_managed_prediction_loader_samples_tokens(monkeypatch, observations):
    from epizoo.data import datasets
    native = datasets.InferenceCellDataset
    def construct(*args, random_sample=False, **kwargs):
        assert random_sample is True
        return native(*args, random_sample=random_sample, **kwargs)
    monkeypatch.setattr(datasets, 'InferenceCellDataset', construct)
    _, sentences, _ = observations
    loader = cell_prediction.inference_loader('epizoo', sentences, 'human', 9, 2)
    assert_sampling(loader.dataset, sentences, lambda row: row[0])


@pytest.mark.parametrize(('package','native_class','option'), [
    ('epiagent','CellDataset','is_random'),
    ('epiagent','TestCellDatasetForOSP','is_random'),
    ('epizoo','InferenceCellDataset','random_sample'),
])
def test_direct_native_construction_keeps_default_and_explicit_false(package, native_class, option, observations):
    from agent.tools.analysis.native_model_objects import build_loader
    data, sentences, _ = observations
    data.obs['sentences'] = [str(s) for s in sentences]
    construction = dict(package=package, dataset=native_class, sentence_key='sentences', species=0, condition_column=None)
    default = build_loader(data, **construction, dataset_kwargs={'max_length':9})
    fixed = build_loader(data, **construction, dataset_kwargs={'max_length':9, option:False})
    token = (lambda row: row) if native_class == 'CellDataset' else (lambda row: row[0])
    assert getattr(default.dataset, option) is True
    assert getattr(fixed.dataset, option) is False
    assert_sampling(default.dataset, sentences, token)
    np.testing.assert_array_equal(token(fixed.dataset[0]), [1, *sentences[0][:7], 2])


@pytest.mark.parametrize('storage', ['dense', 'csr', 'csc'])
def test_native_sentence_order_with_ties_duplicates_and_stored_zeros(storage):
    from scipy import sparse
    import anndata as ad
    from epiagent.tokenization import tokenization

    # The first row is unsorted and has two contributions to feature 1.
    matrix = sparse.csr_matrix(([3., 1., 0., 2., 1.], [3, 1, 2, 1, 0], [0, 5, 5]), shape=(2, 6))
    values = matrix.toarray() if storage == 'dense' else matrix.asformat(storage)
    data = ad.AnnData(values)
    tokenization(data, num_cCREs=6)
    assert data.obs.cell_sentences.tolist() == ['[5,7,4]', '[]']
    if storage == 'csr':
        np.testing.assert_array_equal(data.X.indices, [3, 1, 2, 1, 0])
