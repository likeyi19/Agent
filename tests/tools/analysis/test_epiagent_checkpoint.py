"""Fresh interpreter per phase. Small CPU modules exercise the four deployed loops."""
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from agent.tools.models.training_checkpoint import TrainingState, discover, directory


TASKS = ('UFE','SCA','DI','RDI','OSP','PT')


class Rows(Dataset):
    def __init__(self, task):
        self.task = task

    def __len__(self):
        return 10

    def __getitem__(self, i):
        x = torch.tensor([i, np.random.rand(), random.random(), torch.rand(()).item()])
        if self.task == 'SCA':
            return x, i%2
        if self.task in ('OSP','RDI'):
            row = x, x, i%2, x, x
        else:
            row = x, x, x, x
        return (*row, i%2) if self.task in ('OSP','PT') else row


class Network(torch.nn.Linear):
    def forward(self, input_ids, **kwargs):
        y = torch.nn.functional.dropout(super().forward(input_ids), p=.2)
        self.trace.append(dict(samples=input_ids.detach().tolist(),output=y.detach().tolist()))
        if 'target' in kwargs:
            return y, y.square().mean()
        return dict(transformer_outputs=y[:,None,:], sr_loss=y.square().mean(),
                    cca_loss=y.abs().mean(), predicted_cca_accessibility=None)


class Head(torch.nn.Linear):
    def forward(self, x, **kwargs):
        y = super().forward(x)
        return y, y.square().mean()


def attempt(path):
    return dict(root=str(path), run=path.name, step='train', attempt=1)


def run(path, task, branch):
    from epiagent import train
    from torch.optim.optimizer import register_optimizer_step_post_hook
    random.seed(23)
    np.random.seed(23)
    torch.manual_seed(23)
    root = path/branch
    root.mkdir()
    loader = DataLoader(Rows(task), batch_size=2, shuffle=True, num_workers=int(task in ('DI','PT')))
    model = Network(4, 2)
    model.trace = []
    parent = discover([attempt(path/'partial')], 'latest') if branch == 'resume' else None
    state = TrainingState(attempt(root), task, parent)
    model._agent_resume = state
    if branch == 'partial':
        save = state.complete
        def stop(step, counters):
            save(step, counters)
            if step == 3:
                raise InterruptedError
        state.complete = stop
    args = [model]
    if task in ('OSP','RDI'):
        args.append(Head(2,2))
    name = 'UFE' if task in ('PT','DI') else task
    kwargs = {'scheduler':'NoamLR'} if task == 'DI' else {}
    def updates(optimizer, _args, _kwargs):
        model.trace.append(dict(lrs=[group['lr'] for group in optimizer.param_groups]))
    observer = register_optimizer_step_post_hook(updates)
    try:
        getattr(train,'fine_tune_epiagent_for_'+name)(*args, loader, device='cpu', save_dir=root,
            num_steps=8, warmup_steps=4, save_steps=3, is_logging=False, **kwargs)
    except InterruptedError:
        assert branch == 'partial'
    else:
        assert model.training_observations['executed_iterations'] == 8
    observer.remove()
    (root/'trace.json').write_text(json.dumps(model.trace))


def equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list,tuple)):
        assert len(left) == len(right)
        for a,b in zip(left,right):
            equal(a,b)
    else:
        assert left == right


def test_fresh_process(tmp_path):
    for branch in ('full','partial','resume'):
        subprocess.run([sys.executable, __file__, str(tmp_path), branch], check=True)
    for task in TASKS:
        root = tmp_path/task
        def trace(branch):
            return json.loads((root/branch/'trace.json').read_text())
        assert trace('full') == trace('partial') + trace('resume')
        assert sum('lrs' in item for item in trace('full')) == (16 if task=='RDI' else 8)
        for output in ('model.pth','optimizer.pt', *(['classifier.pth'] if task in ('RDI','OSP') else [])):
            equal(*(torch.load(root/part/output, weights_only=True, map_location='cpu') for part in ('full','resume')))
        record = discover([attempt(root/'full')], 'latest')
        assert record['step'] == 8
        assert discover([attempt(root/'full')], record['checkpoint']) == record
        folder = directory(attempt(root/'full'))
        assert len(list(folder.glob('*.json'))) == 2
        (folder/'999999999999.pt').write_bytes(b'orphan')
        (root/'full'/'optimizer.pt').write_bytes(b'corrupt')
        # A receipt still identifies the exact saved step. Integrity is checked on load.
        assert discover([attempt(root/'full')], 'latest') == record
        assert discover([attempt(root/'full')], record['checkpoint']) == record
        for allowed, key in [([],record['checkpoint']),
                             ([attempt(root/'partial')],'../model.pth')]:
            with pytest.raises(ValueError):
                discover(allowed,key)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for task in TASKS:
        root = Path(sys.argv[1])/task
        root.mkdir(exist_ok=True)
        run(root,task,sys.argv[2])


def test_atomic_and_restore_boundaries(tmp_path):
    from agent.tools.models.training_checkpoint import atomic
    def interrupt(stream):
        stream.write(b'incomplete')
        raise InterruptedError
    with pytest.raises(InterruptedError):
        atomic(tmp_path/'test', interrupt)
    assert not list(tmp_path.iterdir())
    loader = DataLoader(Rows('UFE'), batch_size=2)
    def start(name, *, parent=None, contract='original', horizon=3, **kwargs):
        root = tmp_path/name
        root.mkdir()
        model = Network(4, 2)
        state = TrainingState(attempt(root), contract, parent, **kwargs)
        state.begin(loader, horizon, 2, dict(model=model), {})
        return state, model
    original, model = start('first')
    next(original.batches())
    original.complete(3, dict(skips=1))
    pin = discover([attempt(tmp_path/'first')], 'latest')
    receipt = json.loads((tmp_path/'first'/'resume.json').read_text())
    assert receipt['counters']['optimizer_updates'] == 2 and receipt['checkpoint'] == pin['checkpoint']
    assert str(tmp_path) not in str(receipt)
    for index, options in enumerate([dict(contract='different',horizon=5),dict(horizon=3),
                                   dict(horizon=5,extra_steps=1),dict(warm_start=True,extra_steps=1)]):
        with pytest.raises(ValueError):
            start(f'mismatch-{index}',parent=pin,**options)
    state, branch = start('warm', parent=pin, warm_start=True)
    equal(model.state_dict(), branch.state_dict())
    assert state.step == 0
    state, branch = start('resume', parent=pin, horizon=6, extra_steps=3)
    equal(model.state_dict(), branch.state_dict())
    assert state.step == 3
    root = tmp_path/'first'
    (root/'optimizer.pt').write_bytes(b'corrupt')
    _, branch = start('weights-only', parent=pin, warm_start=True)
    equal(model.state_dict(), branch.state_dict())
    with pytest.raises(ValueError, match='integrity'):
        start('corrupt-resume', parent=pin, horizon=6)
    (root/'optimizer.pt').unlink()
    _, branch = start('without-optimizer', parent=pin, warm_start=True)
    equal(model.state_dict(), branch.state_dict())
    with pytest.raises(ValueError, match='Unsafe'):
        start('missing-resume', parent=pin, horizon=6)
    (root/'model.pth').chmod(0o644)
    with pytest.raises(ValueError, match='Unsafe'):
        start('public-model', parent=pin, warm_start=True)
    (root/'model.pth').rename(root/'old.pth')
    (root/'old.pth').chmod(0o600)
    (root/'model.pth').symlink_to(root/'old.pth')
    with pytest.raises(ValueError, match='Unsafe'):
        start('indirect-model', parent=pin, warm_start=True)
    (root/'model.pth').unlink()
    with pytest.raises(ValueError, match='Unsafe'):
        start('missing-model', parent=pin, warm_start=True)
    legacy = tmp_path/'old'
    legacy.mkdir()
    torch.save(model.state_dict(),legacy/'model.pth')
    with pytest.raises(ValueError):
        discover([attempt(legacy)], 'latest')


def test_checkpoint_download_session_scope(tmp_path):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from fastapi.testclient import TestClient
    from agent.application import InteractiveAgentApplication
    from agent.web.app import create_app
    root = tmp_path/'run'
    root.mkdir()
    loader = DataLoader(Rows('UFE'), batch_size=2)
    original = TrainingState(attempt(root), 'original')
    original.begin(loader, 5, 1, dict(model=Network(4, 2)), {})
    next(original.batches())
    original.complete(1, dict(skips=0))
    service = Mock(spec=InteractiveAgentApplication)
    step = NS(tool_name='fine_tune_foundation_model',step_id='train',attempt_count=1,
              resolved_arguments=dict(output_dir=str(root)))
    service._application = NS(sessions=NS(load=lambda session:NS(turns=[NS(run_id='run')] if session=='owner' else [])),
                              run_store=NS(load=lambda run:NS(steps=[step])))
    prefix = '/api/v1/sessions/owner/training-checkpoints'
    with TestClient(create_app(service)) as client:
        row, = client.get(prefix).json()
        assert not row['training_complete'] and str(tmp_path) not in str(row)
        link = prefix+'/'+row['checkpoint']+'/state'
        result = client.get(link)
        assert result.status_code == 200 and result.content == (original.folder/'000000000001.pt').read_bytes()
        assert result.headers['X-Artifact-Content-SHA256']==row['files']['state']
        assert client.get(link.replace('owner','other')).status_code == 404
        assert client.get(link.removesuffix('state')+'model').status_code == 404
        combined = original.folder/'000000000001.pt'
        combined.write_bytes(b'changed')
        assert client.get(link).status_code == 404
        combined.unlink()
        assert client.get(link).status_code == 404
        pointer = discover([attempt(root)], row['checkpoint'])
        branch = TrainingState(attempt(tmp_path/'branch'), 'original', pointer, warm_start=True)
        with pytest.raises(ValueError, match='Unsafe'):
            branch.begin(loader, 5, 1, dict(model=Network(4, 2)), {})

        original.complete(5, dict(skips=0))
        latest = client.get(prefix).json()[0]
        base = prefix+'/'+latest['checkpoint']
        weights = (root/'model.pth').read_bytes()
        optimizer = root/'optimizer.pt'
        optimizer.write_bytes(b'corrupt')
        for missing in (False, True):
            if missing:
                optimizer.unlink()
            assert client.get(base+'/model').content == weights
            assert client.get(base+'/state').status_code == 404
        (root/'model.pth').write_bytes(b'corrupt')
        assert client.get(base+'/model').status_code == 404
        (root/'model.pth').unlink()
        assert client.get(base+'/model').status_code == 404


def test_managed_trainers_have_no_same_step_retries():
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.error_policy import decide_same_step_recovery
    from agent.tools.analysis.cell_representation import TRAINERS
    from agent.tools.analysis.native_callable import TOOL
    registry=build_default_tool_registry()
    for name in (*TRAINERS, TOOL):
        assert not registry.get(name).retryable_error_codes
        failure=registry.classify_exception(name,InterruptedError(),step_id='train',attempt=1)
        assert not decide_same_step_recovery(failure,attempt=1,max_attempts=2).retry


def test_preparation_distinguishes_parents_and_rechecks_digest(tmp_path,monkeypatch):
    from types import SimpleNamespace as NS
    from agent.tools.models.training_checkpoint import prepare_parent
    from agent.orchestration import prior_outputs
    from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificDiagnostic
    from agent.tools.analysis.cell_representation import TRAIN
    from agent.application.preparation_state import question_text
    source=NS(path='a'*64+'.h5ad',sha256='a'*64)
    from agent.orchestration import build_default_tool_registry
    member=dict(label='uploaded.h5ad', source_path=source.path, source_sha256=source.sha256)
    context=NS(existing=lambda _:source,tool=build_default_tool_registry().get(TRAIN),
               admitted=dict(scientific_context=NS(members=(member,))))
    args=dict(input_path=source.path,checkpoint_step=3)
    attempts=[]
    loader=DataLoader(Rows('UFE'),batch_size=2)
    for number in range(3):
        root=tmp_path/str(number)
        root.mkdir()
        state=TrainingState(attempt(root),'task',source_sha256=source.sha256 if number<2 else 'b'*64)
        state.begin(loader,8,3,dict(model=Network(4,2)),{})
        next(state.batches())
        state.complete(3,dict(skips=0))
        attempts.append((state.attempt,dict(method='epiagent',input_path=source.path,seed=number)))
    def stored(tool,with_arguments):
        assert tool==TRAIN and with_arguments
        return attempts
    monkeypatch.setattr(prior_outputs,'training_attempts',stored)
    with pytest.raises(ScientificInputRequired) as question:
        prepare_parent(TRAIN,args,context)
    req,=question.value.requirements
    assert [item['run'] for item in req.applicability['checkpoint_choices'].values()]==['0','1']
    assert all(item['filename']=='uploaded.h5ad' for item in req.applicability['checkpoint_choices'].values())
    left,right=req.choices
    resolved=prepare_parent(TRAIN,dict(args,resume_checkpoint=right),context)
    assert resolved['steps']==8 and resolved['seed']==1
    for change in [dict(steps=8,extra_steps=2),dict(steps=7),dict(warm_start=True,extra_steps=5),
                   dict(checkpoint_step=2),dict(checkpoint_selection='latest')]:
        with pytest.raises(ScientificDiagnostic):
            prepare_parent(TRAIN,dict(args,resume_checkpoint=right)|change,context)
    with pytest.raises(ScientificInputRequired) as warm:
        prepare_parent(TRAIN,dict(args,checkpoint_selection='warm_start'),context)
    assert '权重' in question_text(vars(warm.value.requirements[0]),'zh-CN')
    with pytest.raises(ScientificInputRequired) as restart:
        prepare_parent(TRAIN,dict(args,resume_checkpoint=right,warm_start=True),context)
    assert restart.value.requirements[0].argument=='steps'
    unique = prepare_parent(TRAIN, dict(args, seed=1), context)
    assert unique['resume_checkpoint'] == right
    (directory(attempts[1][0])/'000000000003.pt').write_bytes(b'corrupt')
    chosen = prepare_parent(TRAIN, dict(args, resume_checkpoint=right), context)
    assert chosen['resume_checkpoint'] == right
    restore = TrainingState(attempt(tmp_path/'restore'), 'task', discover([attempts[1][0]], right))
    with pytest.raises(ValueError, match='integrity'):
        restore.begin(loader, 8, 3, dict(model=Network(4, 2)), {})
    assert prepare_parent(TRAIN,dict(args,resume_checkpoint=left),context)['seed']==0
