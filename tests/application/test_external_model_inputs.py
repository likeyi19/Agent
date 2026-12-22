"""Real attachment preparation, with the provider and science withheld."""
import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest

from agent.tools.analysis import cell_representation as rep
from test_preparation_owner_contracts import Model, setup, confirm_settings


class ReferenceInference(Model):
    def complete(self, *, prompt, response_schema):
        request = json.loads(prompt)
        if 'turn_schema_version' in request:
            roles = [dict(tool=rep.RDI_INFER,port=port,source=f'source.{i}')
                     for i, port in enumerate(('dataset','weights','model_config'))]
            return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',target=rep.RDI_INFER,
                                   roles=roles)))
        if 'semantic_prompt_version' in request:
            roles = request['research_context']['task']['input_roles']
            sources = [dict(target=r['port'],source=dict(kind='input',input=r['input'])) for r in roles]
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=[
                dict(step_id='infer',tool=rep.RDI_INFER,sources=sources,control_dependencies=[])])))
        if 'output_selection_schema_version' in request:
            return json.dumps(dict(outputs=[dict(name='reference',step_id='infer',output_key='analysis_path')]))
        return super().complete(prompt=prompt,response_schema=response_schema)


@pytest.mark.parametrize('mapping',[True,False])
def test_model_and_sidecar_follow_the_same_attachment_roles(tmp_path,monkeypatch,mapping):
    app,executor = setup(tmp_path,ReferenceInference())
    data = ad.AnnData(np.eye(2,dtype='float32'),uns=dict(species='human',assembly='hg38',matrix_semantics='native_tfidf'))
    data.obs['study'] = ['one','two']
    data.write_h5ad(tmp_path/'cells.h5ad')
    (tmp_path/'config.json').write_text(json.dumps(dict(batches=['two','one'] if mapping else [],batch_label='study')))
    (tmp_path/'checkpoint.pth').write_bytes(b'weights are read by the executor only')
    entries = [dict(id='prep',kind='representation_model',resource=dict(method='epiagent',species='human',assembly='hg38'))]
    monkeypatch.setattr(rep,'library',lambda: SimpleNamespace(entries=lambda:entries))
    sources = [app.resources.register(f'item{i}',tmp_path/name,input_type='attachment' if i else 'h5ad',
               label=name,session_id='session',attribution='fixture')
               for i,name in enumerate(('cells.h5ad','checkpoint.pth','config.json'))]
    group = app.resources.compose_group([s.resource_id for s in sources], attachment_candidates=True)
    result = app.submit_turn('session','select','Infer reference embeddings with my EpiAgent_BC checkpoint and config.',
                             expected_generation=0,registered_input=group)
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
            roles = [dict(tool='concat_cells',port=f'dataset_{i+1}',source=f'source.{i}') for i in (0,1)]
            if self.external:
                roles.extend(dict(tool=rep.RDI_INFER,port=key,source=f'source.{i}')
                             for i,key in enumerate(('weights','model_config'),2))
            return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',target=rep.RDI_INFER,
                                   context='new',roles=roles)))
        if 'semantic_prompt_version' in request:
            roles = request['research_context']['task']['input_roles']
            def inputs(tool):
                return [dict(target=r['port'],source=dict(kind='input',input=r['input']))
                        for r in roles if r['tool']==tool]
            dataset = dict(target='dataset',source=dict(kind='step_port',step='combine',source_port='dataset'))
            steps = [dict(step_id='combine',tool='concat_cells',sources=inputs('concat_cells'),control_dependencies=[])]
            sources = [dataset,*inputs(rep.RDI_INFER)]
            if not self.external:
                steps.append(dict(step_id='train',tool=rep.RDI_TRAIN,sources=[dataset],control_dependencies=[]))
                sources.append(dict(target='model',source=dict(kind='step_port',step='train',source_port='model')))
            steps.append(dict(step_id='infer',tool=rep.RDI_INFER,sources=sources,control_dependencies=[]))
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=steps)))
        return super().complete(prompt=prompt,response_schema=response_schema)


@pytest.mark.parametrize('external,grouping',[(True,None),(True,'study'),(True,'configured'),(False,'batch.files'),(False,'dataset')])
def test_multiple_reference_files(tmp_path,monkeypatch,external,grouping):
    app, executor = setup(tmp_path,CombinedReference(external))
    entries = [dict(id='prep',kind='representation_model',resource=dict(method='epiagent',species='human',assembly='hg38'))]
    monkeypatch.setattr(rep,'library',lambda:SimpleNamespace(entries=lambda:entries,check=lambda e:e['resource']))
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
    seen = set()
    for _ in range(6):
        if turn.status != 'clarification':
            break
        keys = [(o['argument'],o['step_id']) for o in turn.clarification_choices]
        fields = {arg for arg,_ in keys}
        assert not fields & seen and not fields & {'batch_label','label'}, keys
        assert len({step for arg,step in keys if arg=='matrix_semantics'}) <= 1
        seen.update(fields)
        answers = dict(matrix_semantics='native_tfidf')
        if 'source_label' in fields:
            answers['source_label'] = next(o['choice_identity'] for o in turn.clarification_choices
                if o['argument']=='source_label' and o.get('batch_label',o['choice_identity'])==grouping)
        assert fields, turn.preparation_question
        turn = confirm_settings(app,turn,choices=answers)
    assert executor.plans, (turn.error,seen)
    combine,*steps = executor.plans[0].steps
    assert [s.tool_name for s in steps] == ([rep.RDI_INFER] if external else [rep.RDI_TRAIN,rep.RDI_INFER])
    assert ('source_label' in seen) == (grouping in ('study','batch.files'))
    assert 'matrix_semantics' in seen
    expected = {'batch.files':'source_file_', 'configured':'study'}.get(grouping,grouping or 'dataset')
    assert combine.arguments.get('label') == ('source_file_' if grouping=='batch.files' else None)
    assert combine.arguments.get('source_label') == ('dataset' if not grouping else None)
    for step in steps:
        assert step.arguments.get('batch_label','dataset') == expected
        assert step.arguments['matrix_semantics']=='native_tfidf'
    if external:
        assert steps[-1].arguments['weights_path'] == str(paths[-2])
