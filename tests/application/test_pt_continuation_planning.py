"""Offline language decisions, real candidate planning, Session source binding and preparation."""
import json
import pytest
from pathlib import Path
import anndata as ad
import numpy as np
from agent.application import InteractiveAgentApplication
from agent.application.shared_resources import ScientificResourceLibrary
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry
from agent.tools._file_identity import file_closure
from agent.tools.analysis import cell_representation as rep
from agent.tools.analysis.sequence_prediction import write
from agent.tools.analysis.unified_annotation import Gene, Vocabulary
from agent.tools.data.authority_context import current
from test_session_scientific_context import Replay,request_source
from test_interpretation_protocol import execute

GENES='ARID3A BRF2 CAD CDC5L CEBPB GABPA GATA1 HINFP POLR1D ZNF407'.split()
TRAIN,PREDICT=rep.PT_TRAIN,rep.PT_PREDICT


class PTReplay(Replay):
    target=TRAIN
    explicit=True
    def complete(self, *, prompt, response_schema):
        value=json.loads(prompt)
        roles=[dict(tool=self.target,port='dataset',source='source.0')] if self.explicit else []
        if 'turn_schema_version' in value:
            if self.target==TRAIN:
                decision=execute([],target=TRAIN,roles=roles)
            else:
                groups=value['dialogue']['result_groups']
                group,=[g for g in groups if g['tool']==TRAIN]
                assert any(c['argument']=='held_out' and c['count']==10 for c in group['collections'])
                print('offered',group['handle'],group['collections'],flush=True)
                retain=[dict(result=group['handle'],argument='held_out',consumer_tool=PREDICT,
                             consumer_argument='target_genes',collection=True,requested_count=10)]
                literal=dict(tool=PREDICT,argument='target_genes',items=GENES,evidence=self.text)
                decision=execute([] if self.collection else [literal],target=PREDICT,context='current',
                    input_results=[group['handle']] if self.explicit else [],roles=roles,
                    retain_parameters=retain if self.collection else [])
            return json.dumps(dict(turn_schema_version=1,decision=decision,language='zh'))
        if 'semantic_prompt_version' in value:
            self.calls.append(value)
            # No model handle or inherited data path in the scripted plan.
            sources=[request_source('dataset','reference_path' if self.target==TRAIN else 'query_path')] if self.explicit else []
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=[
                dict(step_id='model_step',tool=self.target,sources=sources,control_dependencies=[])])))
        if 'output_selection_schema_version' in value:
            return json.dumps(dict(outputs=[dict(name='result',step_id='model_step',
                output_key='model_path' if self.target==TRAIN else 'analysis_path')],**({'retain':[]} if value['output_selection_schema_version']==2 else {})))
        if 'dialogue_schema_version' in value and value.get('focus')!='outcome':
            claims=value['evidence']['claims']
            return json.dumps(dict(**({'language':'zh'} if 'language' in response_schema['properties'] else {}),
                support='supported', paragraphs=[dict(text='训练已完成。',kind='finding',
                    citations=[claims[0]['claim_id']],comparisons=[])]))
        return super().complete(prompt=prompt,response_schema=response_schema)


@pytest.fixture
def accepted_pt(tmp_path,monkeypatch):
    provider=PTReplay()
    catalog=ScientificResourceLibrary(tmp_path/'library')
    paths={key:tmp_path/key for key in ('checkpoint','vocabulary','frequency')}
    for key,path in paths.items():
        path.write_text(key)
    resource=catalog.install('representation_model',dict(method='epiagent',species='human',assembly='hg38',
        files={k:file_closure([v])[0] for k,v in paths.items()}),
        label='panel',version='1',provenance='synthetic',usage='binding only')
    vocab=Vocabulary([Gene(f'HGNC:{i}',g) for i,g in enumerate([*GENES,'X'],1)])
    monkeypatch.setattr(rep,'library',lambda:catalog)
    monkeypatch.setattr(rep.perturbation_panel,'training_resources',lambda _:dict(hgnc=dict(path='fixture')))
    monkeypatch.setattr(rep.perturbation_panel,'vocabulary',lambda *a,**kw:vocab)
    data=ad.AnnData(np.eye(12))
    data.obs['condition']=['ctrl',*GENES,'X']
    path=tmp_path/'filtered.h5ad'
    data.write_h5ad(path)
    bound=[]
    def worker(operation,payload,local):
        args=payload['values']
        if payload['tool']==PREDICT:
            bound.append(args)
            raise ValueError('Binding test stops before model inference')
        assert payload['tool']==TRAIN
        root=Path(args['output_dir'])
        root.mkdir(parents=True,exist_ok=True)
        training=dict(task=TRAIN,method='epiagent',species='human',assembly='hg38',source_sha256=registered.source_sha256,
            model_resource=resource['id'],resources=resource['resource']['files'],condition_column='condition',
            control_label='ctrl',held_out=GENES,supervised=['X'],training_rows=1,conditioned_rows=1,decoder_features=12,
            supervised_neighbors={},annotation_resources=dict(hgnc='b'*64),
            graph=dict(genes=[*GENES,'X'],hgnc={v:k for k,v in vocab.names.items()}))
        pub=rep.OWNERS[TRAIN].publication
        record=dict(arguments=args,result=dict(status='success',method='epiagent',species='human',n_cells=12,runtime_seconds=0.),
            contract=pub.contract,profile=pub.profile,sources=file_closure([path,*paths.values()]),
            execution_identity=payload['execution_identity'],native_completion='succeeded',output_files=[],
            provenance=dict(method='epiagent',species='human',assembly='hg38',model_resource=resource['id']),
            training=training,diagnostic_fixture=True)
        write(root/'training.json',training)
        for name in pub.files(record):
            (root/name).touch()
        record.update(files=file_closure(root.iterdir()),output_files=sorted(p.name for p in root.iterdir()))
        pin=write(root/'manifest.json',record)
        current().register_execution(pub.kind,root,payload['execution_identity'])
        return pub.verify_publication(root/'manifest.json',expected_sha256=pin)
    monkeypatch.setattr(rep,'call',worker)
    app=InteractiveAgentApplication(tmp_path/'workspace',approved_source_roots=(tmp_path,),
        model_profiles=(PlanningModelProfile('offline','scripted',provider.model_id),),default_profile_id='offline',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:provider}))
    app.create_session('s')
    registered=app.resources.register('panel',path,input_type='h5ad',label='filtered input',session_id='s',attribution='test')
    group=app.resources.compose_group([registered.resource_id],attachment_candidates=True)
    settings=dict(method='epiagent',species='human',assembly='hg38',matrix_semantics='peak_counts',steps=1,
                  condition_column='condition',control_label='ctrl',training_genes=['X'])
    first=app.submit_turn('s','train','Train PT',expected_generation=0,registered_input=group,
        attachment_ids=[registered.resource_id],parameter_overrides=[
            dict(tool=TRAIN,argument=k,value=v) for k,v in settings.items()])
    assert first.status=='succeeded',first.to_dict()
    state=app._application.sessions.load('s')
    revision,=state.revisions
    output,=revision.outputs
    parent=app._application.run_store.load(revision.run_id).steps[0]
    return app, provider, revision, output, parent, registered, group, path, bound


def test_planned_pt_continuations(accepted_pt):
    app, provider, revision, output, parent, registered, group, path, bound = accepted_pt
    provider.target=PREDICT
    for explicit in (False,True):
        for collection in (True,False):
            provider.explicit,provider.collection=explicit,collection
            provider.text='使用刚才训练好的模型，预测对照组细胞分别受到'+(
                '训练时留出的10个基因' if collection else ' '+'、'.join(GENES)+' 基因')+'扰动后的染色质可及性信号。'
            extra=dict(registered_input=group,attachment_ids=[registered.resource_id],selected_results=[
                dict(revision_id=revision.revision_id,output_name=output.name,
                     accepted_step_sha256=output.accepted_step_sha256)]) if explicit else {}
            before=len(bound)
            outcome=app.submit_turn('s',f'pt-{explicit}-{collection}',provider.text,expected_generation=1,**extra)
            print(explicit,collection,str(outcome.to_dict())[:650],flush=True)
            assert len(bound)==before+1 and outcome.status=='failed'
            args=bound[-1]
            assert args['trained_model_sha256']==parent.result['manifest_sha256']
            assert args['input_path']==str(path) and args['target_genes']==GENES
            assert args['control_label']=='ctrl' and args['condition_column']=='condition'
            assert args['query_population']=='by_condition'
            print('prepared',dict(explicit=explicit, collection=collection, source=path.name,
                source_sha256=registered.source_sha256, model=args['trained_model_sha256'],
                targets=args['target_genes'], group=args['condition_column'], control=args['control_label'],
                population=args['query_population']),flush=True)
    assert len([c for c in provider.calls if 'semantic_prompt_version' in c])==5


def test_pt_result_edits(accepted_pt,monkeypatch):
    from agent.application.structured_parameters import result_parameters

    app, provider, revision, _, parent, _, _, _, _ = accepted_pt
    steps = result_parameters(app._application.sessions,'s',revision.revision_id)['steps']
    editable = {r['argument'] for r in steps[0]['parameters'] if r['editable']}
    print('editable', sorted(editable))
    submitted = []
    def stop(operation,payload,local):
        assert payload['tool'] == TRAIN
        submitted.append(payload['values'])
        raise ValueError('Stop before PT')
    monkeypatch.setattr(rep,'call',stop)
    def edit(turn, **changes):
        result=app.submit_turn('s',turn,'',expected_generation=1,rerun_revision_id=revision.revision_id,
            parameter_overrides=[dict(tool=TRAIN,step_id=parent.step_id,argument=k,value=v)
                                 for k,v in changes.items()])
        print(turn,result.status,result.error,len(submitted),flush=True)
        return result
    original=parent.resolved_arguments['pt_panel_sha256']
    edit('split',training_genes=GENES)
    assert submitted and submitted[-1]['training_genes']==GENES
    print('changed panel pin',submitted[-1]['pt_panel_sha256']!=original)
    assert submitted[-1]['pt_panel_sha256']!=original
    assert {'training_genes','control_label','steps'} <= editable
    assert not {'held_out_genes','supervision'} & editable
    edit('steps',steps=100)
    assert len(submitted)==2 and submitted[-1]['steps']==100
    assert submitted[-1]['pt_panel_sha256']==original
    assert all('held_out_genes' not in r and 'supervision' not in r for r in submitted)
    assert edit('incompatible',resume_checkpoint='a'*64,training_genes=GENES).status=='failed'
    assert edit('control',control_label='X').status=='failed'
    assert edit('guided',held_out_genes=['X']).status=='failed'
    assert len(submitted)==2
