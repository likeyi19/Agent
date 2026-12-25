"""Offline language decisions, real candidate planning, Session source binding and preparation."""
import json
import pytest
from pathlib import Path
import anndata as ad
import numpy as np
from agent.application import InteractiveAgentApplication
from test_preparation_owner_contracts import confirm_settings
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
        if 'turn_schema_version' in value:
            dialogue = value['dialogue']
            self.files = dialogue.get('current_turn_sources') or [dialogue['session_files'][0]['source']]
            if self.target==TRAIN:
                decision=dict(kind='execute_plan',target=TRAIN,input_files=self.files)
            else:
                groups=value['dialogue']['result_groups']
                group,=[g for g in groups if g['tool']==TRAIN and g['source_port']=='model']
                assert any(c['argument']=='held_out' and c['count']==10 for c in group['collections'])
                print('offered',group['handle'],group['collections'],flush=True)
                decision=dict(kind='execute_plan',target=PREDICT,context='current',
                    input_results=[group['handle']],input_files=self.files)
            return json.dumps(dict(turn_schema_version=1,decision=decision,language='zh'))
        if 'semantic_prompt_version' in value:
            self.calls.append(value)
            sources=[request_source('dataset', self.files[0])]
            if self.target == TRAIN:
                catalog = value['research_context']['task']['shared_resources']
                base, = [r for r in catalog if r['kind'] == 'representation_model']
                sources.append(dict(target=base['argument'],source=dict(kind='value',value=base['id'])))
            if self.target == PREDICT:
                handle = next(item['handle'] for item in value['active_outputs'] if item['source_port']=='model')
                sources.append(dict(target='model', source=dict(kind='context',handle=handle)))
                if self.collection:
                    sources.append(dict(target='target_genes', source=dict(kind='collection', handle=handle,
                        argument='held_out', requested_count=10)))
                else:
                    sources.append(dict(target='target_genes', source=dict(kind='json',json=json.dumps(GENES))))
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                products=[dict(name='result',step_id='model_step',product=value['products'][self.target]['complete'],use=[])], steps=[
                dict(step_id='model_step',tool=self.target,sources=sources,control_dependencies=[])])))
        if 'dialogue_schema_version' in value and value.get('focus')!='outcome':
            claims=value['evidence']['claims']
            return json.dumps(dict(**({'language':'zh'} if 'language' in response_schema['properties'] else {}),
                support='supported', paragraphs=[dict(text='训练已完成。',kind='finding',
                    citations=[claims[0]['claim_id']],comparisons=[])]))
        return super().complete(prompt=prompt,response_schema=response_schema)


@pytest.fixture
def accepted_pt(tmp_path,monkeypatch,request):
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
    monkeypatch.setattr(rep.perturbation_panel,'hgnc_resource',lambda _:dict(path='fixture'))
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
            control_label='ctrl', held_out=GENES if 'training_genes' in args else [],
            supervised=args.get('training_genes', [*GENES, 'X']), training_rows=1,conditioned_rows=1,decoder_features=12,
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
    app=InteractiveAgentApplication(tmp_path/'workspace',approved_source_roots=(tmp_path,), scientific_resource_root=tmp_path/'library',
        model_profiles=(PlanningModelProfile('offline','scripted',provider.model_id),),default_profile_id='offline',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:provider}))
    app.create_session('s')
    registered=app.resources.register('panel',path,input_type='h5ad',label='filtered input',session_id='s',attribution='test')
    group=app.resources.compose_group([registered.resource_id],attachment_candidates=True)
    settings=dict(method='epiagent',species='human',assembly='hg38',matrix_semantics='peak_counts',steps=1,
                  condition_column='condition',control_label='ctrl',training_genes=['X'])
    with monkeypatch.context() as historical:
        if hasattr(request, 'param'):
            settings['seed'] = 123
        if getattr(request, 'param', None) == 'legacy':
            # Only the historical producer signed the omitted native default.
            del settings['training_genes']
            historical.setattr(rep, '_prepare_pt_panel', lambda *a: None)
        first=app.submit_turn('s','train','Train PT',expected_generation=0,registered_input=group,
            attachment_ids=[registered.resource_id],parameter_overrides=[
                dict(step_id='model_step',tool=TRAIN,argument=k,value=v) for k,v in settings.items()])
        first = confirm_settings(app, first)
    assert first.status=='succeeded',first.to_dict()
    state=app._application.sessions.load('s')
    revision,=state.revisions
    output, = [o for o in revision.outputs if o.source_port == 'model']
    parent=app._application.run_store.load(revision.run_id).steps[0]
    return app, provider, revision, output, parent, registered, group, path, bound


def test_planned_pt_continuations(accepted_pt):
    app, provider, revision, output, parent, registered, group, path, bound = accepted_pt
    from agent.application.dialogue_evidence import _explicit_user_parameter_facts
    sessions = app._application.sessions
    run = app._application.run_store.load(revision.run_id).to_run_result()
    facts, = _explicit_user_parameter_facts(sessions, sessions.load('s'), run, parent, run.plan.steps[0])
    assert facts.value['parameters']['training_genes'] == 'explicit_user_instruction'
    # Prediction consumes neither the unselected diagnostics nor transport table.
    transport = Path(parent.result['manifest_path']).with_name('ot_matches.tsv.gz')
    assert transport.is_file()
    transport.write_bytes(b'damaged unused training output')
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
    edit('split',training_genes=GENES)
    assert submitted and submitted[-1]['training_genes']==GENES
    assert {'training_genes','control_label','steps'} <= editable
    assert not {'held_out_genes','supervision'} & editable
    edit('steps',steps=100)
    assert len(submitted)==2 and submitted[-1]['steps']==100
    assert submitted[-1]['training_genes']==list(parent.resolved_arguments['training_genes'])
    assert all('held_out_genes' not in r and 'supervision' not in r for r in submitted)
    assert edit('incompatible',resume_checkpoint='a'*64,training_genes=GENES).status=='failed'
    assert edit('control',control_label='X').status=='failed'
    assert edit('guided',held_out_genes=['X']).status=='failed'
    assert len(submitted)==2


@pytest.mark.parametrize('accepted_pt', ['explicit', 'legacy'], indirect=True)
def test_edit_accepted_continuation(accepted_pt, monkeypatch):
    from agent.tools import training_progress
    from agent.tools.models import training_checkpoint as checkpoint
    app, _, revision, _, parent, registered, group, path, _ = accepted_pt
    original = parent.resolved_arguments
    attempt = training_progress.identity(revision.run_id, parent.step_id, parent.attempt_count, original['output_dir'])
    folder = checkpoint.directory(attempt)
    folder.mkdir(mode=0o700)
    member = folder/'000000000001.pt'
    member.write_bytes(b'fixture')
    member.chmod(0o600)
    record = dict(version=checkpoint.VERSION, attempt=checkpoint.public_pointer(dict(attempt=attempt))['attempt'],
                  step=1, horizon=1, source_sha256=registered.source_sha256, split=False,
                  files=dict(state=checkpoint.file_sha256(member)))
    pin = checkpoint.digest(record)
    receipt = folder/f'000000000001-{pin}.json'
    receipt.write_text(json.dumps(record))
    receipt.chmod(0o600)
    settings = dict(method='epiagent', steps=5, resume_checkpoint=pin)
    result = app.submit_turn('s', 'resume', 'Train PT', expected_generation=1, registered_input=group,
        attachment_ids=[registered.resource_id], parameter_overrides=[
            dict(step_id='model_step',tool=TRAIN, argument=k, value=v) for k,v in settings.items()])
    result = confirm_settings(app, result)
    assert result.status == 'succeeded', (result.error, result.clarification_choices)
    resumed = app._application.sessions.load('s').revisions[-1]
    step, = app._application.run_store.load(resumed.run_id).steps
    assert step.resolved_arguments['resume_checkpoint'] == pin
    assert ('training_genes' in step.resolved_arguments) == ('training_genes' in original)
    handed = []

    def stop(operation, payload, local):
        handed.append(payload)
        raise ValueError('Stop before PT')

    monkeypatch.setattr(rep, 'call', stop)

    def edit(name, value, turn=None):
        return app.submit_turn('s', turn or 'edit-'+name, '', expected_generation=2, rerun_revision_id=resumed.revision_id,
            parameter_overrides=[dict(tool=TRAIN, step_id=step.step_id, argument=name, value=value)])

    for name, value in [('steps', 100), ('log_steps', 2), ('save_steps', 3)]:
        outcome = edit(name, value)
        assert handed, (name, outcome.error)
        payload = handed.pop()
        args = payload['values']
        assert args[name] == value and args['resume_checkpoint'] == payload['checkpoint_parent']['checkpoint'] == pin
        assert not set(rep.PT_DECLARATIONS).intersection(args)
        assert ('training_genes' in args) == ('training_genes' in original)
        assert rep.training_contract(TRAIN, rep.effective_options(TRAIN, args), []) == rep.training_contract(
            TRAIN, rep.effective_options(TRAIN, original), [])
    for name, value in [('training_genes', GENES), ('seed', 42), ('resume_checkpoint', 'a'*64)]:
        assert edit(name, value).status == 'failed'
        assert not handed
    path.write_bytes(path.read_bytes() + b'changed')
    assert edit('steps', 101, 'changed-source').status == 'failed'
    assert not handed
