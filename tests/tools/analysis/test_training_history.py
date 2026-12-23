"""Exercise native logging boundaries, using reduced CPU models and synthetic inputs."""
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch
from torch.utils.data import DataLoader

from agent.tools import training_history as history, training_progress as progress
from agent.tools.analysis.epizoo_sequence import _train_phase
from agent.tools.analysis.native_model_objects import build_trainer


@pytest.mark.parametrize('task', ['fine_tune', 'imputation', 'cancer', 'posttrain', 'annotation'])
@pytest.mark.parametrize('finish', [False, True])
def test_epizoo_history_matches_native_csv(tmp_path, task, finish):
    from epizoo.data import datasets
    from epizoo.models.epizoo import EpiZoo, EpiZooConfig
    from epizoo.models.epizoo_anno import EpiZooAnno, EpiZooAnnoConfig
    from epizoo.models.epizoo_cancer import EpiZooCancer, EpiZooCancerConfig
    from epizoo.models.epizoo_di import EpiZooDI
    from epizoo.models.epizoo_x import EpiZooX, EpiZooXConfig

    params = dict(vocab_size=20, emb_dim=16, num_layers=1, num_heads=2,
                  max_rank=16, use_flash_attn=False, use_moe=False)
    sentences = [[4 + i, 11] for i in range(6)]
    sizes = dict(human_num_ccres=8, mouse_num_ccres=8)
    classes = [0, 1] * 3
    config = dict(device='cpu', max_steps=5, log_steps=2, warmup_steps=2, save_steps=5)
    if task == 'annotation':
        model = EpiZooAnno(EpiZooAnnoConfig(**params, num_classes=2))
        dataset = datasets.CellDatasetAnno(sentences, classes)
        collate = datasets.collate_fn_anno
        config['eval_steps'] = 3
    else:
        config.update(mode='sr_cca', sr_weight=.8, cca_weight=.2)
        collate = datasets.collate_fn
        if task == 'posttrain':
            model = EpiZooX(EpiZooXConfig(**params))
            dataset = datasets.CellDatasetX(sentences, num_ccres=16)
            collate = datasets.collate_fn_x
        else:
            params.update(human_vocab_size=8, mouse_vocab_size=8)
            if task == 'cancer':
                model = EpiZooCancer(EpiZooCancerConfig(**params))
                dataset = datasets.CellDatasetCancer(sentences, [0]*6, classes, **sizes)
                collate = datasets.collate_fn_cancer
            elif task == 'imputation':
                model = EpiZooDI(EpiZooConfig(**params))
                data = ad.AnnData(sparse.eye(6, 8, format='csr', dtype='f4'))
                dataset = datasets.CellDatasetDI(data, sentences, 0, **sizes)
            else:
                model = EpiZoo(EpiZooConfig(**params))
                dataset = datasets.CellDataset(sentences, [0]*6, **sizes)
    loader = DataLoader(dataset, batch_size=2, collate_fn=collate)
    trainer = build_trainer(model, loader, config, {}, tmp_path, posttraining=task == 'posttrain',
                            annotation=task == 'annotation', cancer=task == 'cancer',
                            val_loader=loader if task == 'annotation' else None)
    attempt = progress.identity('run', task, 1, tmp_path)
    with progress.scope(attempt):
        progress.observe_trainer(trainer)
        if finish:
            progress._finish_path(attempt).touch()
        trainer.train()
        if task != 'posttrain':
            from agent.tools.models.epizoo import save_final_weights
            save_final_weights(trainer)
            directory = tmp_path / trainer.cfg.output_dir
            torch.testing.assert_close(torch.load(directory/'model.pth', weights_only=True), model.state_dict())
            assert not list(directory.glob('*_5.pth'))
        summary = history.publish(tmp_path, dict(requested_iterations=trainer.cfg.max_steps,
                                                **progress.trainer_observations(trainer)))
    table = pd.read_csv(tmp_path / history.TABLE, sep='\t')
    assert summary == json.loads((tmp_path / history.SUMMARY).read_text())
    assert (tmp_path / history.FIGURE).read_bytes().startswith(b'\x89PNG')
    if finish:
        assert summary['requested_iterations'] == 5
        assert summary['completion_reason'] == 'user_requested'
        assert summary['train']['step'] == summary['executed_iterations'] == summary['optimizer_updates'] == 1
        assert list(table.window_steps) == [1]
        return
    assert summary['train']['step'] == 5
    train = table.loc[table.split == 'train']
    assert list(train.step) == [2, 4, 5]
    # Annotation and post-training reset the running sums at epoch boundaries.
    assert list(train.window_steps) == ([2, 1, 1] if task in ('annotation', 'posttrain') else [2, 2, 1])
    assert list(train.epoch) == [1, 2, 2]
    native = pd.read_csv(trainer.log_path)
    actual = table.set_index('step').loc[native.global_step]
    for key, other in [('lr', 'learning_rate'), ('loss', 'loss'), ('acc', 'acc'), ('macro_f1', 'macro_f1'),
                       ('cca_loss', 'cca_loss'), ('sr_loss', 'sr_loss'), ('cca_auroc', 'auroc')]:
        if key in native:
            np.testing.assert_allclose(actual[other], native[key])
    if task == 'annotation':
        assert summary['val']['step'] == 3
        assert pd.isna(train.iloc[0].best_val_loss)
        assert summary['val']['best_val_loss'] == summary['val']['loss'] == trainer.best_val_loss
        assert np.isinf(native.loc[native.split == 'val', 'best_val_loss']).all()
        assert list(table.split) == ['train', 'val', 'train', 'train']
    else:
        np.testing.assert_allclose(train.loss, .8*train.sr_loss + .2*train.cca_loss, rtol=1e-6)


@pytest.mark.parametrize('finish', [False, True])
def test_sequence_epoch_means_and_specialization(tmp_path, monkeypatch, finish):
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 4)
            self.head = torch.nn.Linear(4, 2)

        def forward(self, input_ids, attention_mask):
            return self.head(self.backbone(input_ids))

    model = Network()
    batch = dict(input_ids=torch.ones(2, 2), attention_mask=torch.ones(2, 2), signal=torch.ones(2, 2))
    measurements = history.TrainingHistory(tmp_path, None)
    if finish:
        from agent.tools.analysis import epizoo_sequence as sequence
        attempt = progress.identity('run', 'sequence', 1, tmp_path)
        var = pd.DataFrame(dict(special=[True, True, False]), index=['a', 'b', 'c'])
        genome = dict(assembly='test', species='test', genome=dict(fasta=dict(sha256='fixture')))
        monkeypatch.setattr(sequence, 'selected_model', lambda *a, **kw: ('source', []))
        monkeypatch.setattr(sequence.native, 'bundle_metadata', lambda _: dict(max_tokens=8, cell_context_species='test', tokenizer={}))
        monkeypatch.setattr(sequence.native, 'load_bundle', lambda *a: model)
        monkeypatch.setattr(sequence.native, 'loader', lambda seqs, **kw: [batch] * len(seqs))
        monkeypatch.setattr(sequence.native, 'save_bundle', lambda *a: {})
        monkeypatch.setattr(sequence.inputs, 'training_data', lambda *a: (
            var, np.ones((3,2)), ['a', 'b'], None, 'signal', dict(source_assembly='test'), []))
        monkeypatch.setattr(sequence.inputs, 'regions', lambda *a: (
            ['A']*3, [('chr1', i, i+1) for i in range(3)], genome, []))
        monkeypatch.setattr(sequence.inputs, 'split_regions', lambda *a: np.array(['train']*3))
        progress._finish_path(attempt).touch()
        with progress.scope(attempt):
            result, _, provenance = sequence._train(dict(device='cpu', batch_size=1, epochs=3, warmup_epochs=1,
                specialization_epochs=2, specialization_key='special'), tmp_path)
        assert result['phases'] == [dict(phase='warmup', attempted=1, updates=1, skipped=0)]
        summary = provenance['training_summary']
        assert summary['completion_reason'] == 'user_requested'
        assert summary['requested_iterations'] == 13 and summary['executed_iterations'] == 1
        assert not (tmp_path / 'specialization').exists()
        checkpoint, = (tmp_path / 'standard').glob('*.pth')
        assert checkpoint.name == 'step_1.pth'
        for key, value in torch.load(checkpoint, weights_only=True).items():
            assert torch.equal(value, model.state_dict()[key])
        return
    for phase, warmup in [('standard', 1), ('specialization', 0)]:
        _, _, epochs, counts, native, _ = _train_phase(model, [batch]*3, tmp_path, phase,
            dict(epochs=1+warmup, warmup_epochs=warmup, device='cpu', logging_steps=2), measurements)
        assert sum(p['updates'] for p in counts.values()) == len(epochs)*3
        assert epochs[-1]['loss'] == float(native[-1]['train_loss'])
    rows = pd.read_csv(tmp_path / history.TABLE, sep='\t')
    assert list(rows.phase) == ['warmup', 'warmup', 'joint', 'joint', 'specialization', 'specialization']
    assert list(rows.step) == [2, 3, 4, 6, 2, 3]
    assert [p.get('chart_step', p['step']) for p in measurements.live()] == [2, 3, 4, 6, 8, 9]
    assert list(rows.window_steps) == [2, 3, 1, 3, 2, 3]
    assert rows.backbone_learning_rate.isna().tolist() == [True, True, False, False, False, False]
    assert rows.aggregation.eq('epoch_to_date').all()


def test_attempt_prefix_and_nonfinite_values(tmp_path):
    parent = progress.identity('run', 'train', 1, tmp_path)
    child = progress.identity('run', 'train', 2, tmp_path)
    first = history.TrainingHistory(tmp_path, parent)
    first(1, 1, 0., 0., acc=float('nan'))
    saved = first.checkpoint()
    first(2, 1, 999., .2, acc=.9)
    second = history.TrainingHistory(tmp_path, child)
    second.restore(parent, saved)
    second(2, 1, .25, .1, acc=.5)
    assert history.attempt_path(parent).read_text().count('999') == 1
    assert '999' not in history.attempt_path(child).read_text()
    assert first.live()[0]['loss'] == 0 and 'acc' not in first.live()[0]


def test_bounded_live_history_and_interrupted_branch(tmp_path):
    from types import SimpleNamespace

    attempt = progress.identity('run', 'train', 1, tmp_path)
    owner = SimpleNamespace()
    with progress.scope(attempt):
        progress.observe_trainer(owner)
        for step in range(1, 1003):
            owner._history_observer(step, 1, 10 / step, .01, window_steps=1)
            if step % 5 == 0:
                owner._history_observer(step, 1, 1 / step, .01, split='val')
        owner._iteration_observer(1002, 1002, 1001)
    live = json.loads(progress._path(attempt).read_text())['observation']
    assert live['history_sampled'] and live['skipped'] == 1
    for split, first, last, numerator in [('train', 1, 1002, 10), ('val', 5, 1000, 1)]:
        series = [r for r in live['history'] if r['split'] == split]
        assert (series[0]['step'], series[-1]['step']) == (first, last)
        assert 60 <= len(series) <= 120
        assert all(r['loss'] == numerator / r['step'] for r in series)
    assert len(history.attempt_path(attempt).read_text().splitlines()) == 1203
    child = history.TrainingHistory(tmp_path, progress.identity('run', 'train', 2, tmp_path))
    saved = owner._history_observer.checkpoint()
    child.restore(attempt, saved)
    assert child.live() == live['history']
    history.attempt_path(attempt).unlink()
    other = history.TrainingHistory(tmp_path, progress.identity('run', 'train', 3, tmp_path))
    with pytest.warns(UserWarning, match='Previous training records unavailable'):
        other.restore(attempt, saved)
    assert not other.live()
