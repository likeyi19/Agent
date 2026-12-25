"""Real attachment preparation, with the provider and science withheld."""
import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest

from agent.tools.analysis import cell_representation as rep
from test_preparation_owner_contracts import Model, setup, confirm_settings


@pytest.fixture
def preprocessing(monkeypatch):
    entries = [dict(id='prep',kind='representation_model',resource=dict(method='epiagent',species='human',assembly='hg38',files={}))]
    monkeypatch.setattr(rep,'library',lambda:SimpleNamespace(entries=lambda:entries,check=lambda e:e['resource']))


class ReferenceInference(Model):
    target = rep.RDI_INFER
    ports = ('dataset','weights','model_config')

    def complete(self, *, prompt, response_schema):
        request = json.loads(prompt)
        if 'turn_schema_version' in request:
            self.files = request['dialogue']['current_turn_sources']
            return json.dumps(dict(turn_schema_version=1, language='en', decision=dict(kind='execute_plan',
                target=self.target,candidates=[self.target],input_files=self.files,input_results=[])))
        if 'semantic_prompt_version' in request:
            sources = [dict(target=port, source=dict(kind='input',input=handle))
                       for port, handle in zip(self.ports, self.files, strict=True)]
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                products=[dict(name='reference',step_id='infer',product=request['products'][self.target].get('complete', 'model'),use=[])], steps=[
                dict(step_id='infer',tool=self.target,sources=sources,control_dependencies=[])])))
        return super().complete(prompt=prompt,response_schema=response_schema)


def test_uploaded_weights_reach_one_editable_training_review(tmp_path, preprocessing):
    model = ReferenceInference()
    model.target, model.ports = rep.TRAIN, ('dataset','weights')
    app, executor = setup(tmp_path, model)
    data = ad.AnnData(np.eye(2), uns=dict(species='human',assembly='hg38',matrix_semantics='peak_counts'))
    data.write_h5ad(tmp_path/'cells.h5ad')
    (tmp_path/'weights.pth').write_bytes(b'opened only by the execution worker')
    sources = [app.resources.register(f'item{i}',tmp_path/name,input_type='attachment' if i else 'h5ad',
               label=name,session_id='session',attribution='fixture')
               for i,name in enumerate(('cells.h5ad','weights.pth'))]
    group = app.resources.compose_group([s.resource_id for s in sources], attachment_candidates=True)
    turn = app.submit_turn('session','train','Continue training my EpiAgent weights.', expected_generation=0,
        registered_input=group, parameter_overrides=[dict(step_id='infer',tool=rep.TRAIN,argument=k,value=v)
        for k,v in dict(method='epiagent',steps=3,device='cpu').items()])
    assert turn.status == 'clarification' and not executor.plans, turn.to_dict()
    assert sources[1].source_sha256[:12] in turn.response.text, turn.to_dict()
    assert 'steps' not in {q['argument'] for q in turn.clarification_choices}
    result = confirm_settings(app, turn, {'batch_size':1})
    assert executor.plans, result.to_dict()
    step, = executor.plans[0].steps
    assert step.arguments['steps'] == 3 and step.arguments['batch_size'] == 1
    assert step.arguments['weights_sha256'] == sources[1].source_sha256
    assert not step.arguments.get('resume_checkpoint')


@pytest.mark.parametrize('mapping',[True,False])
def test_model_and_sidecar_follow_the_same_attachment_roles(tmp_path,preprocessing,mapping):
    app,executor = setup(tmp_path,ReferenceInference())
    data = ad.AnnData(np.eye(2,dtype='float32'),uns=dict(species='human',assembly='hg38',matrix_semantics='native_tfidf'))
    data.obs['study'] = ['one','two']
    data.write_h5ad(tmp_path/'cells.h5ad')
    (tmp_path/'config.json').write_text(json.dumps(dict(batches=['two','one'] if mapping else [],batch_label='study')))
    (tmp_path/'checkpoint.pth').write_bytes(b'weights are read by the executor only')
    sources = [app.resources.register(f'item{i}',tmp_path/name,input_type='attachment' if i else 'h5ad',
               label=name,session_id='session',attribution='fixture')
               for i,name in enumerate(('cells.h5ad','checkpoint.pth','config.json'))]
    group = app.resources.compose_group([s.resource_id for s in sources], attachment_candidates=True)
    result = app.submit_turn('session','select','Infer reference embeddings with my EpiAgent_BC checkpoint and config.',
                             expected_generation=0,registered_input=group,parameter_overrides=[dict(
                                 step_id='infer',tool=rep.RDI_INFER,argument='model_resource_id',value='prep')])
    if not mapping:
        assert not executor.plans and result.status == 'clarification',result.to_dict()
        assert {c['argument'] for c in result.clarification_choices} == {'model_labels'}
        result = confirm_settings(app,result,{'model_labels':'two,one'})
    assert executor.plans, result.to_dict()
    step, = executor.plans[0].steps
    assert step.tool_name == rep.RDI_INFER
    for role,source in zip(('weights','model_config'),sources[1:]):
        assert step.arguments[role+'_path'] == source.source_path
        assert step.arguments[role+'_sha256'] == source.source_sha256
    assert step.arguments['batch_label'] == 'study'


@pytest.mark.parametrize('tool',[rep.OSP_TRAIN,rep.PT_TRAIN,rep.RDI_TRAIN])
def test_saved_native_download_uses_checkpoint_budget(tmp_path,tool):
    from agent.application.delivery_policy import DeliveryPolicy
    from agent.application.interactive import _ScientificMatrixArtifact
    from agent.application.matrix_delivery import MatrixDownloadPreparer, MatrixDeliveryError
    from agent.tools._file_identity import file_sha256

    path = tmp_path/'model.pth'
    path.write_bytes(b'controlled model bytes')
    size = path.stat().st_size
    manifest = dict(tool_name=tool,contract=rep.OWNERS[tool].CONTRACT)
    artifact = _ScientificMatrixArtifact(None,path,tmp_path,file_sha256(path),size,manifest['contract'],manifest,path.name)
    policy = DeliveryPolicy(source_bytes=8,delivered_bytes=8,checkpoint_bytes=size)
    with MatrixDownloadPreparer(policy).prepare(artifact) as download:
        saved = tmp_path/'saved'
        saved.write_bytes(b''.join(download.iter_chunks()))
        assert file_sha256(saved) == download.sha256 == artifact.sha256
    with pytest.raises(MatrixDeliveryError) as failure:
        MatrixDownloadPreparer(DeliveryPolicy(checkpoint_bytes=size-1)).prepare(artifact)
    assert failure.value.code == 'SCIENTIFIC_DOWNLOAD_LIMIT'


class CombinedReference(ReferenceInference):
    def __init__(self, external):
        super().__init__()
        self.external = external

    def complete(self, *, prompt, response_schema):
        request = json.loads(prompt)
        if 'turn_schema_version' in request:
            self.files = request['dialogue']['current_turn_sources']
            return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',target=rep.RDI_INFER,
                input_files=self.files, candidates=['concat_cells',rep.RDI_INFER] + ([] if self.external else [rep.RDI_TRAIN]))))
        if 'semantic_prompt_version' in request:
            from test_direct_task import operation, file_input, operand, product
            combine = operation('combine','concat_cells',*(file_input(handle,'datasets') for handle in self.files[:2]))
            batch = {'batch.files':'source_file_', 'configured':'study'}.get(self.grouping, self.grouping or 'dataset')
            if not self.grouping:
                combine['sources'].append(operand('source_label','registered_choice',choice='dataset'))
            if self.grouping=='batch.files':
                combine['sources'].append(operand('label','value',value=batch))
            steps = [combine]
            dataset = operand('dataset','step_port',step='combine',source_port='dataset')
            settings = [operand('batch_label','value',value=batch),operand('matrix_semantics','value',value='native_tfidf')]
            sources = [dataset,*settings]
            if self.external:
                sources.extend([file_input(self.files[2],'weights'), file_input(self.files[3],'model_config')])
            else:
                steps.append(operation('train',rep.RDI_TRAIN,dataset,*settings))
                sources.append(operand('model','step_port',step='train',source_port='model'))
            steps.append(operation('infer',rep.RDI_INFER,*sources))
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=steps,
                products=[product('combine'),product('infer')] + ([] if self.external else [product('train','model')]))))
        return super().complete(prompt=prompt,response_schema=response_schema)


@pytest.mark.parametrize('external,grouping',[(True,None),(True,'study'),(True,'configured'),(False,'batch.files'),(False,'dataset')])
def test_multiple_reference_files(tmp_path,preprocessing,external,grouping,monkeypatch):
    from agent.orchestration.executor import PlanExecutor
    from agent.tools import _native_process
    model = CombinedReference(external)
    model.grouping = grouping
    app, executor = setup(tmp_path,model)
    stop = executor.execute
    monkeypatch.setattr(_native_process,'call',lambda operation, args, local:local())
    def execute(plan, **kwargs):
        if [s.tool_name for s in plan.steps] == ['concat_cells']:
            executor.plans.append(plan)
            return PlanExecutor.execute(executor, plan, **kwargs)
        return stop(plan, **kwargs)
    monkeypatch.setattr(executor,'execute',execute)
    paths = []
    for i in (0,1):
        data = ad.AnnData(np.eye(2,dtype='float32')*.2,uns=dict(species='human',assembly='hg38'))
        data.obs_names = [f'{i}-{j}' for j in (0,1)]
        if grouping:
            data.obs['dataset'] = str(i) if grouping=='dataset' else ['a','b']
            data.obs['study'] = str(i)
            data.obs['source_file'] = 'original'
        paths.append(tmp_path/f'{i}.h5ad')
        data.write_h5ad(paths[-1])
    if external:
        paths.extend([tmp_path/'model.pt',tmp_path/'settings.json'])
        paths[-2].write_bytes(b'fixture')
        config = dict(architecture='EpiAgent_BC',config=dict(batch_num=2),batches=['1','0'])
        if grouping == 'configured':
            config['batch_label'] = 'study'
        elif grouping == 'study':
            config['batch_label'] = 'previous_batch'
        paths[-1].write_text(json.dumps(config))
    ids = [app.resources.register(f'item{i}',path,input_type='attachment' if i>=2 else 'h5ad',
           label=path.name,session_id='session',attribution='fixture').resource_id for i,path in enumerate(paths)]
    turn = app.submit_turn('session','select','Integrate both references with EpiAgent.',
        expected_generation=0,attachment_ids=ids,registered_input=app.resources.compose_group(ids,attachment_candidates=True))
    for _ in range(6):
        if turn.status != 'clarification':
            break
        assert not any(c['argument'] in ('batch_label','label','source_label','matrix_semantics')
                       for c in turn.clarification_choices)
        turn = confirm_settings(app,turn,choices={'model_resource_id':'prep'})
    assert turn.error and turn.error.code=='TEST_SCIENCE_WITHHELD', turn.to_dict()
    combine,*steps = [step for plan in executor.plans for step in plan.steps]
    assert [s.tool_name for s in steps] == ([rep.RDI_INFER] if external else [rep.RDI_TRAIN,rep.RDI_INFER])
    expected = {'batch.files':'source_file_', 'configured':'study'}.get(grouping,grouping or 'dataset')
    assert combine.arguments.get('label') == ('source_file_' if grouping=='batch.files' else None)
    assert combine.arguments.get('source_label') == ('dataset' if not grouping else None)
    for step in steps:
        assert step.arguments.get('batch_label','dataset') == expected
        assert step.arguments['matrix_semantics']=='native_tfidf'
    if external:
        assert steps[-1].arguments['weights_path'] == str(paths[-2])


def test_sequence_training_review(tmp_path, monkeypatch):
    # Load the installed CPU training config and get_device without importing GPU encoders.
    from importlib.util import find_spec
    from pathlib import Path
    from types import ModuleType
    import sys
    root = Path(find_spec('epizoo').origin).parent
    for name in ('epizoo','epizoo.train','epizoo.inference'):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split('.')[1:]))]
        monkeypatch.setitem(sys.modules, name, package)
    for name in ('epizoo.train.seq','epizoo.train.loss','epizoo.inference.utils'):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, None)
            del sys.modules[name]
    from agent.tools.analysis import epizoo_sequence as seq, sequence_reference
    model = ReferenceInference()
    model.target, model.ports = seq.TRAIN, ('dataset','weights','group_embeddings')
    app, executor = setup(tmp_path, model)
    genome = dict(kind='genome', id='mouse-genome', label='Mouse', resource=dict(
        assembly='mm10', species=dict(taxonomy_id=10090, scientific_name='Mus musculus')))
    monkeypatch.setattr(sequence_reference,'qualified_genome_entries',lambda:[genome])
    data = ad.AnnData(np.eye(2), uns=dict(assembly='mm10',species='mouse',matrix_semantics='peak_counts'))
    data.obs['cell_type'] = ['B','T']
    data.var['split'] = 'train'
    data.var['special'] = [True,False]
    data.write_h5ad(tmp_path/'cells.h5ad')
    (tmp_path/'model.pth').write_bytes(b'withheld')
    np.save(tmp_path/'groups.npy',np.eye(2))
    sources = [app.resources.register(f'item{i}',tmp_path/name,input_type='attachment' if i else 'h5ad',
               label=name,session_id='session',attribution='fixture')
               for i,name in enumerate(('cells.h5ad','model.pth','groups.npy'))]
    group = app.resources.compose_group([s.resource_id for s in sources], attachment_candidates=True)
    options = dict(genome_resource=genome['id'],group_key='cell_type',model_labels='B,T',model_measurement='CPM',device='cpu',
                   specialization_key='special',specialization_epochs=2)
    turn = app.submit_turn('session','train','Fine-tune my EpiZooSeq model.', expected_generation=0,
        registered_input=group,parameter_overrides=[dict(step_id='infer',tool=seq.TRAIN,argument=k,value=v) for k,v in options.items()])
    assert turn.status == 'clarification' and not executor.plans, turn.to_dict()
    defaults = {c['argument']:c['previous_value'] for c in turn.clarification_choices if c.get('training_review')}
    assert defaults.items() >= dict(epochs=20,warmup_epochs=0,lr_head=1e-4,lr_backbone=1e-5,
                                     batch_size=4).items(), turn.to_dict()
    assert 'specialization_epochs' not in defaults
    edits = dict(epochs=3, batch_size=1, lr_head=.001)
    result = confirm_settings(app,turn,edits)
    assert executor.plans, result.to_dict()
    step, = executor.plans[0].steps
    assert step.arguments.items() >= edits.items() and step.arguments['specialization_epochs'] == 2
