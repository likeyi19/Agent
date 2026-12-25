"""Real conversation and durable execution, scripted language decisions and a tiny CPU backbone."""
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import torch
from scipy import sparse

from agent.application import InteractiveAgentApplication
from test_preparation_owner_contracts import confirm_settings
from agent.application.shared_resources import ScientificResourceLibrary
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry
from agent.tools._file_identity import file_closure
from agent.tools.analysis import cell_representation as representation
from agent.tools.models import epiagent, training_checkpoint as checkpoints
from test_session_scientific_context import Replay, TRAIN, choose
from test_interpretation_protocol import execute


class Conversation(Replay):
    continuation = None

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        if self.continuation and 'turn_schema_version' in value:
            self.file = value['dialogue']['session_files'][0]['source']
            return json.dumps(dict(turn_schema_version=1, language='zh',
                decision=dict(execute([], target=TRAIN, context='current'),input_files=[self.file])))
        if self.continuation and 'semantic_prompt_version' in value:
            products = value['products'][TRAIN]
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan',
                products=[dict(name='延长训练模型' if '保留' in value['user_request'] else '恢复训练模型', step_id='model_step',
                               product=products['complete'], use=[])], steps=[
                dict(step_id='model_step', tool=TRAIN, control_dependencies=[], sources=[
                    dict(target='dataset',source=dict(kind='input',input=self.file)),
                    *[dict(target=row['argument'],source=dict(kind='value',value=row['value']) if 'value' in row
                      else dict(kind='parameter_quote',literal=row['literal'],evidence=row['evidence'])) for row in self.continuation]])])))
        if 'dialogue_schema_version' in value and value.get('focus')!='outcome':
            claims=value['evidence']['claims']
            return json.dumps(dict(**({'language':'zh'} if 'language' in response_schema['properties'] else {}),
                support='supported', paragraphs=[dict(text='训练已完成。',kind='finding',
                    citations=[claims[0]['claim_id']],comparisons=[])]))
        return super().complete(prompt=prompt,response_schema=response_schema)


class TinyBackbone(torch.nn.Linear):
    def __init__(self, trace):
        super().__init__(1, 1)
        self.trace = trace
        self.criterion_CCA = SimpleNamespace()
        self.config = SimpleNamespace(to_dict=lambda: dict(width=1))

    def forward(self, input_ids, **kwargs):
        value = super().forward(input_ids.float().mean(1, keepdim=True))
        self.trace.append((input_ids.tolist(), value.detach().tolist()))
        return dict(sr_loss=value.square().mean(), cca_loss=value.abs().mean(), predicted_cca_accessibility=[])


def test_session_checkpoint_restore(tmp_path, monkeypatch):
    provider = Conversation()
    def restart():
        return InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,),
            model_profiles=(PlanningModelProfile('offline','scripted',provider.model_id),), default_profile_id='offline',
            planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:provider}))

    catalog = ScientificResourceLibrary(tmp_path/'library')
    paths = {key:tmp_path/key for key in ('vocabulary','frequency','checkpoint')}
    paths['checkpoint'].write_bytes(b'tiny CPU model')
    paths['vocabulary'].write_text(''.join(f'chr1\t{i}\t{i+1}\n' for i in range(10)))
    with paths['frequency'].open('wb') as f:
        np.save(f, np.ones(10))
    catalog.install('representation_model', dict(method='epiagent',species='human',assembly='hg38',
        files={k:file_closure([v])[0] for k,v in paths.items()}),
        label='tiny',version='1',provenance='synthetic',usage='CPU test')
    data = ad.AnnData(sparse.eye(10, format='csr', dtype='f4'))
    data.var_names = [f'chr1:{i}-{i+1}' for i in range(10)]
    trace = []
    monkeypatch.setattr(representation, 'library', lambda:catalog)
    monkeypatch.setattr(representation, 'call', lambda operation,payload,local:local())
    loads = []
    def load_model(source, *args, **kwargs):
        model = TinyBackbone(trace)
        loads.append(isinstance(source, dict))
        if loads[-1]:
            model.load_state_dict(source, assign=True)
        return model
    monkeypatch.setattr(epiagent,'load_model',load_model)
    from torch.optim.optimizer import register_optimizer_step_post_hook
    hook = register_optimizer_step_post_hook(
        lambda opt,*_:trace.append(tuple(g['lr'] for g in opt.param_groups)))
    complete = checkpoints.TrainingState.complete
    def save(state, step, counters):
        complete(state,step,counters)
        if interrupt and step==3:
            raise InterruptedError('interrupted after a durable save')
    monkeypatch.setattr(checkpoints.TrainingState,'complete',save)
    app = restart()
    try:
        for sid,interrupt in [('full',False), ('session',True)]:
            app.create_session(sid)
            path = tmp_path/(sid+'.h5ad')
            data.write_h5ad(path)
            registered=app.resources.register('scientific-dataset-'+sid,path,input_type='h5ad',label='CPU dataset',
                session_id=sid,attribution='local test')
            group=app.resources.compose_group([registered.resource_id],attachment_candidates=True)
            settings=dict(method='epiagent',steps=8,device='cpu',batch_size=2,warmup_steps=4,save_steps=3,
                          species='human',assembly='hg38',matrix_semantics='peak_counts')
            outcome=app.submit_turn(sid,'first','Train EpiAgent.', expected_generation=0,
                registered_input=group,attachment_ids=[registered.resource_id],
                parameter_overrides=[dict(step_id='model_step',tool=TRAIN,argument=k,value=v) for k,v in settings.items()])
            outcome = confirm_settings(app, outcome)
            print('start',sid,outcome.status, str(outcome.to_dict())[:550],flush=True)
            assert outcome.status==('failed' if interrupt else 'succeeded'), outcome.to_dict()
            if not interrupt:
                continuous=trace.copy()
                trace.clear()
        assert trace==continuous[:6]
        paths['checkpoint'].unlink()
        interrupt=False
        app=restart()
        def saved(sid):
            return list(checkpoints.session_checkpoints(app._application,sid))
        pointer, record = saved('session')[0]
        assert pointer['step']==3 and record['horizon']==8
        assert not list(checkpoints.session_checkpoints(app._application,'full',pointer['checkpoint']))
        text='从最新的检查点继续训练到第8步'
        provider.continuation=[
            dict(tool=TRAIN, argument='checkpoint_selection', literal='最新的检查点', value='latest', evidence=text),
            dict(tool=TRAIN, argument='steps', literal='8', evidence=text)]
        question=app.submit_turn('session','continue',text,expected_generation=0)
        print("selection",question.to_dict(), flush=True)
        assert question.status=='clarification'
        label=question.clarification_choices[0]['display_label']
        assert question.clarification_choices[0]['checkpoint_time'] == record['saved_at']
        assert 'session.h5ad' in label and '3 / 8' in label and record['saved_at'] in label
        assert '结果' not in label and 'model_step' not in label and 'turn-' not in label
        assert pointer['checkpoint'] not in question.clarification_choices[0]['display_label']
        result=choose(app,question,'restore','resume_checkpoint',pointer['checkpoint'],generation=0)
        print('restore',str(result.to_dict())[:500])
        result = confirm_settings(app, result)
        assert result.status=='succeeded',result.to_dict()
        assert continuous==trace
        parent, record=saved('session')[0]
        assert parent['attempt']['run']!=pointer['attempt']['run']
        assert record['parent']['checkpoint']==pointer['checkpoint']
        assert record['counters']['optimizer_updates']==8
        for key in ('model','state'):
            def load(pair):
                return torch.load(checkpoints.member_path(pair[0]['attempt'],pair[1],key),weights_only=True)
            def compare(a,b):
                if isinstance(a,torch.Tensor):
                    assert torch.equal(a,b)
                elif isinstance(a,dict):
                    assert a.keys()==b.keys()
                    for k in a: compare(a[k],b[k])
                elif isinstance(a,(tuple,list)):
                    for left,right in zip(a,b,strict=True): compare(left,right)
                else:
                    assert a==b
            compare(load((parent,record)),load(saved("full")[0]))
        text='从最新检查点再训练2步，保留原模型'
        provider.continuation=[
            dict(tool=TRAIN,argument='checkpoint_selection',literal='最新检查点',value='latest',evidence=text),
            dict(tool=TRAIN,argument='extra_steps',literal='2',evidence=text)]
        question=app.submit_turn('session','extend',text,expected_generation=1)
        labels=[choice['display_label'] for choice in question.clarification_choices if choice.get('argument')=='resume_checkpoint']
        assert len(labels)==2 and any('结果 1' in label and '8 / 8' in label for label in labels)
        assert any('session.h5ad' in label and '3 / 8' in label for label in labels)
        print('Extend candidates',labels)
        result=choose(app,question,'extension','resume_checkpoint',parent['checkpoint'])
        result = confirm_settings(app, result)
        assert result.status=='succeeded',result.to_dict()
        from agent.application.structured_parameters import interaction_options
        from agent.application.turn_context import result_reference
        state = restart()._load('session')
        sessions = app._application.sessions
        choices = interaction_options(sessions, state)['results']
        assert [(c['reference']['label'], c['reference']['revision_number']) for c in choices if c['model']] == [
            ('model.pth', 1), ('model.pth', 2)]
        assert len({c['object_id'] for c in choices}) == len(choices)
        original, child = state.revisions
        assert all(o.run_id == child.run_id for o in child.outputs)
        retained = original.outputs[0]
        historical = dict(revision_id=original.revision_id, output_name=retained.name,
                          accepted_step_sha256=retained.accepted_step_sha256)
        ref = result_reference(sessions, state, historical)
        assert ref['revision_number'] == 1 and ref['revision_id'] == original.revision_id
        assert saved('session')[0][1]['step']==10
        assert saved('session')[0][1]['counters']['optimizer_updates']==10
        print('Restored 3 to 8, exact next batch, learning rates, model, optimizer and RNG. Extended to 10.')
        text='只加载第3步的权重重新训练2步'
        provider.continuation=[
            dict(tool=TRAIN,argument='checkpoint_selection',literal='只加载',value='warm_start',evidence=text),
            dict(tool=TRAIN,argument='checkpoint_step',literal='3',evidence='第3步'),
            dict(tool=TRAIN,argument='steps',literal='2',evidence='重新训练2步')]
        result=app.submit_turn('session','warm',text,expected_generation=2)
        result = confirm_settings(app, result)
        assert result.status=='succeeded',result.to_dict()
        record=saved('session')[0][1]
        assert loads == [False, False, True, True, True]
        assert record['warm_start'] and record['parent']['checkpoint']==pointer['checkpoint']
        assert record['step']==record['counters']['optimizer_updates']==2
        print('Warm start from step 3, 2 new updates.')
    finally:
        hook.remove()


def test_checkpoint_labels_reuse_task_and_result_metadata():
    from agent.application.preparation_state import _checkpoint_labels
    from agent.locales import catalog_names, message, task_message

    runs = ['turn-' + 'a'*63 + suffix + ':run' for suffix in '012']
    revisions = [SimpleNamespace(run_id=run) for run in ('other', 'earlier', runs[0])]
    options = {str(i): dict(run=run, operation='model_step', attempt=1, saved=5000,
                            target=25000, filename='input.h5ad') for i, run in enumerate(runs)}
    options['0']['saved_at'] = '2026-12-15 14:32+08:00'
    for tool in representation.TRAINERS:
        req = dict(tool_name=tool, applicability=dict(checkpoint_choices=options))
        for lang in catalog_names():
            labels = _checkpoint_labels(req, lang, revisions)
            assert len(set(labels.values())) == 3
            assert all(task_message(lang, tool) in label and 'model_step' not in label
                       and 'turn-' not in label for label in labels.values())
            assert message(lang, 'results.item') + ' 3' in labels['0']
            assert '14:32' in labels['0'] and '#' not in labels['0']
            assert all('input.h5ad' in labels[k] and '#' in labels[k] and '14:32' not in labels[k]
                       for k in ('1','2'))
            if lang in ('zh-CN','en'):
                assert '5,000 / 25,000' in labels['0']
            only = dict(req, applicability=dict(checkpoint_choices={'1':options['1']}))
            assert '#' not in _checkpoint_labels(only, lang)['1']
