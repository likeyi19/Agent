"""Lightweight native POT, preparation and fresh training boundary checks."""
from inspect import signature
import json

import anndata as ad
import numpy as np
import ot
import pandas as pd
import pytest
from scipy import sparse
import torch

from epiagent import train, utils
from epiagent.model import EpiAgent
from agent.tools import training_progress as progress
from agent.tools.analysis import cell_representation as owner
from agent.tools.analysis.native_callable_worker import metadata
from agent.tools.models import ccre_knockout as ko, epiagent, epiagent_osp as osp, epiagent_pt as pt


def fixture():
    labels = ['R','S'] + ['R']*7 + ['S']*8
    obs = pd.DataFrame(dict(condition=labels, kind=['A']*2 + ['B']*15,
        cell_sentences=[json.dumps([4+i]) for i in range(17)]), index=[f'{i:03}' for i in range(17)])
    return ad.AnnData(sparse.eye(17, dtype='float32', format='csr'), obs=obs,
                      obsm={'zero': np.random.default_rng(9).normal(size=(17, 8))})


def test_managed_ot_contracts():
    for tool in (owner.OSP_TRAIN, owner.PT_TRAIN, owner.RDI,
                 owner.ko.REFERENCE, owner.ko.EVALUATE):
        assert signature(getattr(owner, tool)).parameters['ot_max_iterations'].default == 2_000_000
    assert 'ot_max_iterations' not in signature(owner.predict_osp_response).parameters
    for fn in (utils.generate_adata_for_OSP, utils.generate_adata_for_RDI):
        spec = metadata('utils.'+fn.__name__, fn)
        assert 'ot_max_iterations' in spec['signature'] and '_observe' not in spec['signature']
        assert '_pairs' not in spec['signature']


def test_group_failure_and_progress(tmp_path):
    data = fixture()
    identity = progress.identity('run','step',1,tmp_path/'step')
    trace = []
    with progress.scope(identity, trace.append), pytest.warns(UserWarning, match='numItermax'), \
            pytest.raises(utils.OptimalTransportError, match='optimality'):
        utils.generate_adata_for_OSP(data, 'zero', 'condition', 'R', 'S', 'kind', 1,
                                     _observe=progress.observe_ot)
    first, last = trace[0]['ot_groups']
    assert first['success'] and first['group'] == 'A'
    assert last['group'] == 'B' and (last['source_cells'], last['target_cells']) == (7,8)
    assert not last['success'] and last['numItermax'] == 1 and last['solver_seconds'] >= 0
    assert last['result_code'] == 3 and 'optimality' in last['warning']
    obs = json.loads(progress._path(identity).read_text())['observation']
    assert obs == dict(phase='preparing_ot', completed=1, total=2)


def test_direct_pot_and_distinct_objectives(monkeypatch):
    data = fixture()
    values = data.obsm['zero']
    a, b = np.arange(2,9), np.arange(9,17)
    cost = ot.dist(values[b], values[a], metric='cosine')
    plan = ot.emd(ot.unif(len(b)), ot.unif(len(a)), cost, numItermax=2_000_000)
    idx = plan.argmax(0)
    calls = []

    def observe(fn):
        def run(*args, **kwargs):
            calls.append((fn.__name__, kwargs['numItermax']))
            return fn(*args, **kwargs)
        return run

    for name in ('emd','emd2'):
        monkeypatch.setattr(ot, name, observe(getattr(ot, name)))
    for left, right in zip(utils.match_control_cells(values,a,b),
                           (b[idx],cost[idx,np.arange(7)],plan[idx,np.arange(7)])):
        np.testing.assert_array_equal(left, right)
    table = ko.match_states(values, b, a, 10_000_000)
    np.testing.assert_array_equal(table.a_index, b[idx])
    assert ko.wasserstein(values[a], values[a], 12345) == pytest.approx(0, abs=1e-7)
    utils.generate_adata_for_RDI(data, 'zero', 'condition', 23456)
    signal = np.ones((3,1000))
    utils.osp_response_metrics(signal[0],signal[0]*0,signal[0],signal,sparse.csr_matrix(signal),
                               np.arange(1000), np.ones(1000), 34567)
    assert calls == [('emd',2_000_000),('emd',10_000_000),('emd2',12345),('emd',23456),('emd2',34567)]
    for bad in (0,-1,True,1.5):
        with pytest.raises(ValueError, match='positive integer'):
            utils.match_control_cells(values,a,b,bad)


@pytest.mark.parametrize('task', ['osp','pt'])
def test_two_independent_stages_and_fresh_model(task, monkeypatch, tmp_path):
    config = dict(vocab_size=21, num_layers=1, embedding_dim=16, num_attention_heads=2,
                  max_rank_embeddings=12, use_flash_attn=False)
    graph = dict(genes=['S'],edge_index=[[0],[0]],edge_weight=[1.])
    monkeypatch.setattr(pt, 'vocabulary', lambda path: None)
    monkeypatch.setattr(pt, 'observed_graph', lambda *a: ({'S':'S'},graph))
    checkpoint = tmp_path/'original.pth'
    torch.manual_seed(19)
    original = EpiAgent(**config)
    torch.save(original.state_dict(), checkpoint)
    bindings = {k: dict(sha256=k, size_bytes=1) for k in ('vocabulary','frequency')}
    data = fixture()
    # The first stimulated cell exceeds the eight-cCRE budget during preparation and training.
    data.X = sparse.vstack([data.X[:1], sparse.csr_matrix([[1.]*12 + [0.]*5]), data.X[2:]], format='csr')
    data.obs.loc['001', 'cell_sentences'] = json.dumps(list(range(4, 16)))
    calls, samples, prior = [], [], []
    embed, emd = epiagent.embed, ot.emd

    def infer(*args, **kwargs):
        assert kwargs['is_random'] is True
        calls.append('embed')
        return embed(*args, **kwargs)

    def solve(*args, **kwargs):
        calls.append(kwargs['numItermax'])
        return emd(*args, **kwargs)

    class TrainingStop(Exception):
        pass

    def stop(model, *args, **kwargs):
        assert torch.equal(model.cCRE_embedding.weight, original.cCRE_embedding.weight)
        ds = args[-1].dataset
        assert (ds if task == 'osp' else ds.sentences).is_random is True
        rows = ds.adata.obs.to_csv() if task=='osp' else ds.examples.tobytes()
        tokens = ds[0 if task == 'osp' else 1][0].tolist()
        samples.append((rows, torch.get_rng_state().numpy().tobytes(), kwargs['num_steps'], tokens))
        raise TrainingStop

    monkeypatch.setattr(epiagent,'embed',infer)
    monkeypatch.setattr(ot,'emd',solve)
    trainer_name = 'fine_tune_epiagent_for_OSP' if task=='osp' else 'fine_tune_epiagent_for_UFE'
    original_trainer = getattr(train, trainer_name)
    monkeypatch.setattr(train,trainer_name,stop)

    def execute(name, budget=10_000_000, steps=2, source='original', **overrides):
        root = tmp_path/name
        root.mkdir()
        trace = []
        opts = dict(backbone_config=config, condition_column='condition', control_label='R', resting_label='R', stimulated_label='S',
                    cell_type_column='kind', matching_mode='cell_type', context_column='kind', training_genes=None, modality=None,
                    feature_mode='all', top_n=17, features=None, device='cpu', steps=steps, learning_rate=1e-5,
                    warmup_steps=2, log_steps=1, max_length=10, batch_size=4, ot_max_iterations=budget, seed=42)
        opts.update(overrides)
        provenance = dict(source_sha256=source, preparation='ordered_native_tfidf', ot_max_iterations=budget)
        train._seed_osp(opts['seed'])
        calls.clear()
        args = data, checkpoint, None, root, opts, provenance, bindings
        if name == 'success':
            monkeypatch.setattr(train,trainer_name,original_trainer)
            with progress.scope(progress.identity(name,task,1,root), trace.append):
                if task=='osp':
                    result = osp.train(*args, prior=prior)
                else:
                    result = pt.train(*args, dict(hgnc='fixture'), prior=prior)
            assert result['optimizer_updates'] == steps and (root/'model.pth').exists()
            assert json.loads((root/'training.json').read_text())['matching']['numItermax'] == budget
            return trace[0]['stages']
        with pytest.raises(utils.OptimalTransportError if budget==1 else TrainingStop), \
                progress.scope(progress.identity(name,task,1,root), trace.append):
            if task=='osp':
                osp.train(*args, prior=prior)
            else:
                pt.train(*args, dict(hgnc='fixture'), prior=prior)
        for stage,pin in trace[0]['stages'].items():
            if not pin['reused']:
                prior.insert(0,dict(root=str(root),stage=stage,sha256=pin['sha256'],**pin['origin']))
        assert not (root/'model.pth').exists() and not (root/'manifest.json').exists()
        return trace[0]['stages']

    with pytest.warns(UserWarning, match='numItermax'):
        assert set(execute('failure',budget=1)) == {'preparation'}
    assert calls == ['embed',1,1]
    assert execute('retry')['preparation']['reused']
    assert calls == [10_000_000]*2
    assert execute('fresh',steps=7)['matching']['reused']
    assert not calls and samples[0][:2] == samples[1][:2] and samples[1][2] == 7
    (tmp_path/'retry/matching/ot_matches.tsv.gz').write_bytes(b'changed')
    assert not execute('corrupt')['matching']['reused'] and calls == [10_000_000]*2
    assert not execute('pooled',context_column=None,matching_mode='global')['matching']['reused']
    assert calls == [10_000_000]
    for name, change in [('batch',dict(batch_size=2)), ('length',dict(max_length=9)),
                         ('input',dict(source='different'))]:
        assert not execute(name, **change)['preparation']['reused']
        assert calls[0]=='embed'
    # Same data and settings, fresh preparation ('input') versus reuse ('retry').
    assert len(samples[0][-1]) == 10 and samples[0] == samples[-1]
    bindings['frequency']['sha256']='new'
    assert not execute('changed_frequency')['preparation']['reused']
    assert execute('success', steps=1)['matching']['reused'] and not calls
    initial = json.loads((tmp_path/'success'/'training.json').read_text())
    checkpoint = tmp_path/'success'/'model.pth'
    trained = torch.load(checkpoint, weights_only=True)

    def restored(model, *args, **kwargs):
        torch.testing.assert_close(model.state_dict(), trained)
        if task == 'osp':
            torch.testing.assert_close(args[0].state_dict(), torch.load(tmp_path/'success'/'classifier.pth', weights_only=True))
        raise TrainingStop

    monkeypatch.setattr(train,trainer_name,restored)
    execute('restart', source='new', initial_model=initial, auxiliary_path=tmp_path/'success'/'classifier.pth')
    assert calls[0] == 'embed'
    if task == 'osp':
        head = torch.load(tmp_path/'success'/'classifier.pth', weights_only=True)
        checkpoint = tmp_path/'combined.pt'
        torch.save(dict(parts=dict(model=trained, classifier=head)), checkpoint)
        execute('combined', source='new', initial_model=initial)
    else:
        with pytest.raises(ValueError, match='supervision'):
            execute('leak', initial_model=dict(initial, supervised=[], held_out=['S']))


def test_session_scope_is_required_for_stage_resolution():
    from types import SimpleNamespace as Row
    from agent.orchestration.prior_outputs import prior_output_store, prior_stages, session_runs

    step = Row(tool_name=owner.OSP_TRAIN, step_id='osp', attempt_count=1,
               resolved_arguments={'output_dir':'/scientific'})
    trace = Row(step_id='osp', attempt=1, details={'stages':{
        'matching':dict(reused=False,sha256='m'), 'preparation':dict(reused=True,sha256='p')}})
    store = Row(load=lambda run_id: Row(steps=[step], trace=[trace]))
    with prior_output_store(store):
        assert not list(prior_stages(owner.OSP_TRAIN))
        with session_runs(['producer']):
            assert not list(prior_stages(owner.PT_TRAIN))
            assert list(prior_stages(owner.OSP_TRAIN)) == [
                dict(stage='matching',run='producer',step='osp',attempt=1,root='/scientific',sha256='m')]
        assert not list(prior_stages(owner.OSP_TRAIN))
