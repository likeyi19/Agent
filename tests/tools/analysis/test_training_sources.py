"""Reduced native training destinations and explicit starting sources."""
import json
from pathlib import Path

import pytest
import torch

from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificDiagnostic
from agent.tools import training_progress as progress
from agent.tools.analysis import cell_representation as rep
from agent.tools.models import training_checkpoint as ck
from test_epiagent_rdi import controlled_reference
from test_external_inference import attached, zoo_backbone


def test_weights_and_exact_continuation_without_original(tmp_path, monkeypatch):
    from epiagent.model import EpiAgent
    data, args = controlled_reference(tmp_path, monkeypatch, False)
    args.pop('batch_label')
    args.update(max_length=12, batch_size=2, steps=2, save_steps=1)
    model = EpiAgent(vocab_size=11, embedding_dim=16, num_layers=1, num_attention_heads=2,
                     max_rank_embeddings=12, use_flash_attn=False, decoder_features=7)
    weights = tmp_path/'weights'
    torch.save(model.state_dict(), weights)
    start = dict(**attached(weights), num_attention_heads=2, use_flash_attn=False)
    (tmp_path/'checkpoint').unlink()
    loads, assignments, constructions = [], [], []
    load, assign, init = torch.load, EpiAgent.load_state_dict, EpiAgent.__init__

    def read(path, **kwargs):
        assert kwargs['weights_only']
        loads.append(Path(path).name)
        return load(path, **kwargs)

    def restore(self, state, **kwargs):
        assignments.append(kwargs['assign'])
        return assign(self, state, **kwargs)

    def construct(self, **kwargs):
        constructions.append(kwargs['num_attention_heads'])
        init(self, **kwargs)

    monkeypatch.setattr(torch, 'load', read)
    monkeypatch.setattr(EpiAgent, 'load_state_dict', restore)
    monkeypatch.setattr(EpiAgent, '__init__', construct)

    def train(name, parent=None, **settings):
        root = tmp_path/name
        attempt = progress.identity(name, rep.TRAIN, 1, root)
        with progress.scope(attempt):
            rep._execute(rep.TRAIN, args | settings | dict(output_dir=str(root)), None, checkpoint_parent=parent)
        return attempt

    first = train('first', **start)
    weights.unlink()
    pointer = ck.discover([first], 'latest')
    train('continued', pointer, steps=3, extra_steps=1)
    data[:4].write_h5ad(tmp_path/'different.h5ad')
    train('fresh', pointer, warm_start=True, input_path=str(tmp_path/'different.h5ad'),
          steps=1, batch_size=1, learning_rate=.001)
    assert loads == ['weights', 'model.pth', 'optimizer.pt', 'model.pth']
    assert constructions == [2,2,2] and assignments == [True]*3
    for folder, updates in [('continued',3), ('fresh',1)]:
        record = json.loads((tmp_path/folder/'training.json').read_text())
        assert record['optimizer_updates'] == updates
    assert record['training_config']['learning_rate'] == .001
    assert str(tmp_path) not in (tmp_path/'first'/'training.json').read_text()
    print('Managed CPU loads', loads, 'heads', constructions, 'assign', assignments)


def test_ordered_classifier_restoration_and_deliberate_new_head(tmp_path, monkeypatch, zoo_backbone):
    from agent.tools.analysis.native_model_objects import build_model
    from agent.tools.models import cell_prediction

    args, _, path, cfg, files = zoo_backbone
    labels = ['B', 'A']
    model = build_model('epizoo', path, architecture='EpiZooAnno', config=cfg, classes=labels, verified_sha256=files["checkpoint"]["sha256"])
    weights = tmp_path/'classifier'
    torch.save(model.state_dict(), weights)
    args.update(attached(weights), label_column='label', steps=2, warmup_steps=1, use_flash_attn=False, num_attention_heads=2)
    monkeypatch.setattr(rep, 'call', lambda name, args, local: local())
    with pytest.raises(ScientificInputRequired) as missing:
        rep.prepare_operation(args, None, tool=rep.CLASSIFIER)
    assert [r.argument for r in missing.value.requirements] == ['model_labels']
    path.unlink()
    train = cell_prediction.train_classifier
    def observe(method, destination, sentences, encoded, *rest, **kwargs):
        assert encoded == [0,1]
        torch.testing.assert_close(destination.state_dict(), expected)
        return train(method, destination, sentences, encoded, *rest, **kwargs)
    monkeypatch.setattr(cell_prediction, 'train_classifier', observe)
    expected = model.state_dict()
    result = rep._execute(rep.CLASSIFIER, dict(args, model_labels=labels, output_dir=str(tmp_path/'first')), None)
    expected = torch.load(result['model_path'], weights_only=True)
    assert not torch.equal(expected['classifier.fc2.weight'], model.classifier.fc2.weight)
    for key in ('weights_path','weights_sha256','use_flash_attn','num_attention_heads'):
        del args[key]
    selected = dict(args, trained_model_path=result['manifest_path'], trained_model_sha256=result['manifest_sha256'])
    rep._execute(rep.CLASSIFIER, dict(selected, output_dir=str(tmp_path/'second')), None)
    assert str(tmp_path) not in (tmp_path/'second'/'training.json').read_text()
    def replace(method, destination, sentences, encoded, *rest, **kwargs):
        assert encoded == [1,0]
        assert not torch.equal(expected['classifier.fc2.weight'], destination.classifier.fc2.weight)
        assert torch.equal(expected['ccre_emb.weight'], destination.ccre_emb.weight)
        return train(method, destination, sentences, encoded, *rest, **kwargs)
    monkeypatch.setattr(cell_prediction, 'train_classifier', replace)
    rep._execute(rep.CLASSIFIER, dict(selected, from_backbone=True, output_dir=str(tmp_path/'replace')), None)


def test_no_update_is_not_training(tmp_path):
    from agent.tools.training_history import publish
    with pytest.raises(ValueError, match='optimizer update'):
        publish(tmp_path, dict(optimizer_updates=0, executed_iterations=2))


def test_uploaded_weights_do_not_search_history():
    args = dict(weights_path='weights', checkpoint_selection='warm_start')
    assert ck.prepare_parent(rep.TRAIN, args, None) == dict(args, warm_start=True)
    with pytest.raises(ScientificDiagnostic):
        ck.prepare_parent(rep.TRAIN, dict(args,checkpoint_selection='latest'), None)


def test_installed_classifier_continues_without_initial_files(tmp_path, monkeypatch):
    from test_epiagent_checkpoint import equal
    from epiagent.model import EpiAgent_supervised
    from agent.tools._file_identity import file_closure

    data, args = controlled_reference(tmp_path, monkeypatch, False)
    args.pop('batch_label')
    data.obs['cell_type'] = ['T','B','T','B','B','T','B']
    data.write_h5ad(args['input_path'])
    args.update(label_column='cell_type', max_length=12, batch_size=2, save_steps=1)
    cfg = dict(vocab_size=11, embedding_dim=16, num_layers=1, num_attention_heads=2,
               max_rank_embeddings=12, use_flash_attn=False)
    weights, labels = tmp_path/'checkpoint', tmp_path/'classes'
    torch.save(EpiAgent_supervised(**cfg, num_classes=2).state_dict(), weights)
    labels.write_text('["T","B"]')
    resource = rep.library().get('fixture')['resource']
    resource['architecture'] = cfg
    resource['files'].update({Path(p['path']).name:p for p in file_closure([weights, labels])})

    def train(name, steps, parent=None):
        root = tmp_path/name
        attempt = progress.identity(name, rep.CLASSIFIER, 1, root)
        with progress.scope(attempt):
            rep._execute(rep.CLASSIFIER, dict(args, steps=steps, output_dir=str(root)), None, checkpoint_parent=parent)
        assert json.loads((root/'training.json').read_text())['classes'] == ['T','B']
        return ck.discover([attempt], 'latest')

    train('full', 2)
    first = train('first', 1)
    weights.unlink()
    labels.unlink()
    train('resume', 2, first)
    for member in ('model.pth', 'optimizer.pt'):
        a, b = (torch.load(tmp_path/run/member, weights_only=True) for run in ('full','resume'))
        equal(a, b)
    data.obs['cell_type'] = 'unseen'
    data.write_h5ad(args['input_path'])
    with pytest.raises(ValueError, match='Training labels'):
        train('changed', 2, first)


def test_pt_full_decoder_keeps_declared_order():
    import pandas as pd
    from types import SimpleNamespace
    from agent.tools.models.epiagent_pt import decoder_axis
    data = SimpleNamespace(var_names=pd.Index(['x','y','z']))
    axis = decoder_axis(data, None, dict(weights_path='weights'),
                               dict(feature_mode='all', decoder_ccres=['z','x','y']))
    assert list(axis) == [2,0,1]


def test_rdi_restores_batch_axis_and_both_models(tmp_path, monkeypatch):
    from epiagent import train
    from epiagent.model import EpiAgent_BC, classifier
    import pandas as pd
    with monkeypatch.context() as patch:
        data, args = controlled_reference(tmp_path, patch, True)
        catalog = rep.library()
    monkeypatch.setattr(rep,'library',lambda:catalog)
    model = EpiAgent_BC(batch_num=2, vocab_size=11, num_layers=1, embedding_dim=16,
                        num_attention_heads=2,max_rank_embeddings=16,use_flash_attn=False)
    head = classifier(16, 2)
    # Use the same combined save through the receipt and as uploaded weights.
    attempt = progress.identity('original', rep.RDI_TRAIN, 1, tmp_path/'original')
    source = ck.TrainingState(attempt, 'fixture', split=False)
    source.begin(torch.utils.data.DataLoader([0]), 1, 1, dict(
        model=model, classifier=head, optimizer=torch.optim.Adam(model.parameters())), {})
    next(source.batches())
    source.complete(1, dict(skips=0, classifier_skips=0))
    parent = ck.discover([attempt], 'latest')
    saved = ck.TrainingState(attempt, 'fixture', parent, warm_start=True)
    weights = ck.member_path(attempt, saved.record, 'state')
    expected, expected_head = saved.parameters(), saved.parameters('classifier')
    args.update(attached(weights),model_labels=['B','A'],max_length=12,batch_size=3,
                use_flash_attn=False,num_attention_heads=2)
    trainer, load = train.fine_tune_epiagent_for_RDI, torch.load
    reads = []
    def read(path, **kwargs):
        reads.append(path)
        return load(path, **kwargs)
    def observe(actual, auxiliary, loader, **kwargs):
        torch.testing.assert_close(actual.state_dict(), expected)
        torch.testing.assert_close(auxiliary.state_dict(), expected_head)
        rows = pd.read_csv(tmp_path/'integration'/'matching.tsv', sep='\t')
        assert loader.dataset.batch_ids == [args['model_labels'].index(v) for v in rows.study]
        assert set(rows.batch_pair.dropna()) == {'0/1'}
        assert rows.training_row[rows.batch_pair.notna()].str.startswith('rdi/0/1/').all()
        return trainer(actual, auxiliary, loader, **kwargs)
    monkeypatch.setattr(torch, 'load', read)
    monkeypatch.setattr(train, 'fine_tune_epiagent_for_RDI', observe)
    rep._execute(rep.RDI_TRAIN,args,None)
    assert reads == [weights]
    record = json.loads((tmp_path/'integration'/'training.json').read_text())
    assert record['batches'] == ['B','A'] and record['optimizer_updates'] == 1


def test_joint_token_space_survives_retraining(tmp_path, monkeypatch, zoo_backbone):
    from dataclasses import replace
    from agent.tools.models import epizoo
    from agent.tools.data.authority_context import authority_operation, VerificationContext
    from agent.tools.analysis.model_inputs import compatible_preprocessing

    args, _, path, cfg, files = zoo_backbone
    mouse = dict(method='epizoo', species='mouse', assembly='mm10', files=files, architecture=cfg)
    entry = rep.library().install('representation_model', mouse, label='Mouse', version='1',
                                  provenance='Synthetic', usage='Test')
    monkeypatch.setitem(epizoo._SPECIES_BY_NAME, 'mouse', replace(
        epizoo.MOUSE_CONFIG, raw_dimension=5, retained_ccres=4, species_offset=4))

    def train(name, **source):
        return rep._execute(rep.TRAIN, dict(args, steps=2, warmup_steps=1, strategy='FFT/FFT/FFT',
                                            output_dir=str(tmp_path/name), **source), None)

    with authority_operation(VerificationContext()):
        first = train('first')
        path.unlink()
        second = train('second', trained_model_path=first['manifest_path'], trained_model_sha256=first['manifest_sha256'])
        record = json.loads((tmp_path/'second'/'training.json').read_text())
        assert record['checkpoint_sha256'] == first['model_sha256']
        assert compatible_preprocessing(record, mouse, joint=True)
        other = dict(mouse, files=dict(files, checkpoint=dict(sha256='0'*64)))
        assert not compatible_preprocessing(record, other, joint=True)
        query = dict(args, species='mouse', assembly='mm10', model_resource_id=entry['id'])
        result = rep._execute(rep.EMBED, dict(query, output_dir=str(tmp_path/'managed'),
            trained_model_path=second['manifest_path'], trained_model_sha256=second['manifest_sha256']), None)
    portable = rep._execute(rep.EMBED, dict(query, output_dir=str(tmp_path/'portable'),
        **attached(Path(second['model_path'])), **attached(tmp_path/'second'/'training.json', 'model_config')), None)
    assert portable['n_cells'] == result['n_cells'] == 2
    train('bare', **attached(Path(first['model_path'])), num_attention_heads=2, use_flash_attn=False)
    bare = json.loads((tmp_path/'bare'/'training.json').read_text())
    assert not compatible_preprocessing(bare, mouse, joint=True)


@pytest.mark.parametrize('tool,permuted', [
    (rep.PT_TRAIN, False), (rep.PT_TRAIN, True), (rep.OSP_TRAIN, False), (rep.RDI_TRAIN, False)])
def test_task_training_records_only_selected_resources(tmp_path, monkeypatch, tool, permuted):
    from epiagent.model import EpiAgent
    from agent.tools.models import epiagent_pt

    with monkeypatch.context() as patch:
        _, args = controlled_reference(tmp_path, patch, True)
        catalog = rep.library()
    monkeypatch.setattr(rep, 'library', lambda:catalog)
    files = catalog.get('fixture')['resource']['files']
    (tmp_path/'checkpoint').unlink()
    if tool != rep.RDI_TRAIN:
        args['condition_column'] = args.pop('batch_label')
    if tool == rep.PT_TRAIN:
        graph = dict(genes=['B'], edge_index=[[0],[0]], edge_weight=[1.])
        monkeypatch.setattr(rep.perturbation_panel, 'training_resources', lambda _: dict(hgnc=files['vocabulary']))
        monkeypatch.setattr(epiagent_pt, 'vocabulary', lambda _:None)
        monkeypatch.setattr(epiagent_pt, 'observed_graph', lambda *a:({'B':'B'},graph))
        args.update(control_label='A', feature_mode='all')
        if permuted:
            args.update(feature_mode='explicit', features=[f'chr1:{i}-{i+1}' for i in reversed(range(7))])
    elif tool == rep.OSP_TRAIN:
        args.update(resting_label='A', stimulated_label='B', matching_mode='global')

    cfg = dict(num_attention_heads=2, use_flash_attn=False)
    weights = tmp_path/'upload'
    torch.save(EpiAgent(vocab_size=11, embedding_dim=16, num_layers=1, max_rank_embeddings=12,
                        decoder_features=7, **cfg).state_dict(), weights)
    source = attached(weights)
    expected = source['weights_sha256']
    records = []
    for name in ('external', 'selected'):
        root = tmp_path/name
        result = rep._execute(tool, dict(args, output_dir=str(root), max_length=12, batch_size=3,
                                         **cfg, **source), None)
        record = json.loads((root/'training.json').read_text())
        assert record['checkpoint_sha256'] == expected
        assert json.loads((root/'manifest.json').read_text())['training']['resources'] == record['resources']
        if tool == rep.PT_TRAIN:
            assert record['feature_mode'] == ('explicit' if permuted else 'all')
            order = list(range(7))
            assert record['decoder_axis_sha256'] == epiagent_pt._axes(graph, order[::-1] if permuted else order)[1]
            args.pop('feature_mode', None)  # The inherited decoder replaces the fresh-training default.
            args.pop('features', None)
        records.append({k:v['sha256'] for k,v in record['resources'].items()})
        source = dict(trained_model_path=result['manifest_path'], trained_model_sha256=result['manifest_sha256'])
        expected = result['model_sha256']
    assert records == [{k:files[k]['sha256'] for k in ('frequency', 'vocabulary')}]*2
