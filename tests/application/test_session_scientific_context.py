"""Scientific context continuation through real preparation, verification and RunStore."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from agent.application import InteractiveAgentApplication
from test_preparation_owner_contracts import confirm_settings
from agent.application.shared_resources import ScientificResourceLibrary
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import PriorOutputRef
from agent.schemas.orchestration import _serialize
from agent.tools._file_identity import file_closure
from agent.tools.analysis import cell_representation as representation
from agent.tools.analysis.sequence_prediction import write
from agent.tools.data.authority_context import current
from test_response_contracts import OutcomeModel


TRAIN = representation.TRAIN
EMBED = representation.EMBED


def request_source(port, name):
    return dict(target=port, source=dict(kind='input', input=name))


class Replay:
    model_id = 'sci1-replay'

    def __init__(self):
        self.calls = []
        self.tool = TRAIN
        self.use_dataset = True
        self.use_model = True

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        self.calls.append(value)
        if 'turn_schema_version' in value:
            decision = dict(kind='execute_plan', target=self.tool, context='none')
            if self.tool == TRAIN or self.use_dataset:
                decision['roles'] = [dict(tool=self.tool, port='dataset', source='source.0')]
            if self.tool == EMBED:
                decision['context'] = 'current'
            response = dict(turn_schema_version=1, decision=decision)
            if 'language' in response_schema['properties']:
                response['language'] = 'zh' if self.tool == EMBED else 'en'
            return json.dumps(response)
        if 'semantic_prompt_version' in value:
            sources = []
            if self.tool == TRAIN or self.use_dataset:
                sources.append(request_source('dataset', 'input_path'))
            if self.tool == EMBED and self.use_model:
                sources.append(dict(target='model', source=dict(kind='context', handle='ctx.0')))
            step = dict(step_id='model_step', tool=self.tool, sources=sources, control_dependencies=[])
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[step])))
        if 'output_selection_schema_version' in value:
            key = 'model_path' if self.tool == TRAIN else 'analysis_path'
            result = dict(outputs=[dict(name='result', step_id='model_step', output_key=key)])
            if value['output_selection_schema_version'] == 2:
                result['retain'] = []
            return json.dumps(result)
        if value.get('focus') == 'outcome':
            return OutcomeModel('Controlled fixture outcome.').complete(prompt=prompt, response_schema=response_schema)
        # The application has already accepted science here. This replay
        # intentionally ignores generated analysis prose.
        raise AssertionError(sorted(value))

    def close(self):
        pass


@pytest.fixture
def lab(tmp_path, monkeypatch, request):
    fail_training = getattr(request, 'param', False)
    model = Replay()
    catalog = ScientificResourceLibrary(tmp_path/'library')
    paths = {}
    for role in ('checkpoint', 'vocabulary', 'frequency'):
        path = tmp_path/role
        path.write_bytes(('SCI-1 fixture ' + role).encode())
        paths[role] = path
    resource = catalog.install('representation_model',
        dict(method='epiagent', species='human', assembly='hg38',
             files={role:file_closure([path])[0] for role,path in paths.items()}),
        label='SCI-1 fixture', version='1', provenance='Local diagnostic', usage='No native model inference')
    monkeypatch.setattr(representation, 'library', lambda: catalog)
    executed = []

    def fixture_worker(operation, payload, local):
        assert operation == 'cell_representation'
        tool, args, execution_id = (payload[k] for k in ('tool', 'values', 'execution_identity'))
        executed.append(dict(tool=tool, args=args))
        if tool == EMBED or fail_training:
            raise ValueError('SCI-2 diagnostic intentionally withheld this native operation')
        assert tool == TRAIN
        root = Path(args['output_dir'])
        root.mkdir(parents=True, exist_ok=True)
        source_pin, = file_closure([args['input_path']])
        training = dict(task=TRAIN, source_sha256=source_pin['sha256'], method=args['method'], species=args['species'], assembly=args['assembly'],
            model_resource=args['model_resource_id'], architecture={'fixture': True},
            parameters={k:args[k] for k in ('steps','batch_size','learning_rate','warmup_steps')},
            resources={k:{f:v[f] for f in ('sha256','size_bytes')} for k,v in resource['resource']['files'].items()})
        (root/'model.pth').write_bytes(b'SCI-1 fixture bytes (no native weights)')
        write(root/'training.json', training)
        pub = representation.OWNERS[tool].publication
        path = root/'manifest.json'
        pin = write(path, dict(arguments=args, result=dict(status='success', method=args['method'],
            species=args['species'], n_cells=4, runtime_seconds=0.0), sources=file_closure([args['input_path'], *paths.values()]),
            files=file_closure([root/'model.pth',root/'training.json']), contract=pub.contract, profile=pub.profile,
            output_files=['model.pth','training.json'], execution_identity=execution_id, native_completion='succeeded',
            provenance=dict(method=args['method'], species=args['species'], assembly=args['assembly'],
                model_resource=args['model_resource_id']), training=training, diagnostic_fixture=True))
        current().register_execution(pub.kind, root, execution_id)
        return pub.verify_publication(path, expected_sha256=pin)

    monkeypatch.setattr(representation, 'call', fixture_worker)
    app = InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,),
        model_profiles=(PlanningModelProfile('offline','scripted',model.model_id),), default_profile_id='offline',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _:model}))
    app.create_session('session')
    input_path = tmp_path/'source.h5ad'
    ad.AnnData(np.eye(4)).write_h5ad(input_path)
    registered = app.resources.register('scientific-dataset', input_path, input_type='h5ad',
        label='SCI-1 original H5AD', session_id='session', attribution='Controlled Lab fixture')
    group = app.resources.compose_group([registered.resource_id], attachment_candidates=True)
    first = app.submit_turn('session','train','Fine-tune method=epiagent, steps=2, batch_size=8, learning_rate=0.0001, warmup_steps=1.',
        expected_generation=0, registered_input=group, attachment_ids=[registered.resource_id],
        parameter_overrides=[dict(tool=TRAIN, argument=key, value=value) for key,value in
                             dict(method='epiagent',steps=2,batch_size=8,learning_rate=0.0001,warmup_steps=1).items()])
    assert first.status=='clarification', first.to_dict()
    first = choose(app, first, 'train-species', 'species', 'human', generation=0)
    assert first.status=='clarification', first.to_dict()
    first = choose(app, first, 'train-assembly', 'assembly', 'hg38', generation=0)
    first = confirm_settings(app, first)
    if fail_training:
        assert first.status == 'failed', first.to_dict()
        model.tool = EMBED
        return app, registered, model, resource, executed
    assert first.status=='succeeded', first.to_dict()
    state = app._application.sessions.load('session')
    assert state.active_revision_id == first.revision_id and state.generation == 1
    revision, = state.revisions
    run = app._application.run_store.load(revision.run_id)
    step, = run.steps
    assert revision.outputs[0].accepted_step_sha256 and step.verification.artifact_authority is not None
    assert step.resolved_arguments['input_path'] == str(input_path)
    assert step.resolved_arguments['species'] == 'human'
    assert step.resolved_arguments['assembly'] == 'hg38'
    assert step.resolved_arguments['model_resource_id'] == resource['id']
    answers = [a for i in state.interactions if i.preparation for a in i.preparation['answers']]
    assert any(a['argument']=='species' and a['value']=='human' for a in answers)
    assert any(a['argument']=='assembly' and a['value']=='hg38' for a in answers)
    manifest, _ = representation.OWNERS[TRAIN].load(step.result['manifest_path'], step.result['manifest_sha256'])
    assert manifest['training']['source_sha256'] == registered.source_sha256
    assert manifest['training']['method'] == 'epiagent'
    assert manifest['training']['species'] == 'human'
    assert manifest['training']['assembly'] == 'hg38'
    assert manifest['training']['model_resource'] == resource['id']
    assert app.resources.load(registered.resource_id).record_sha256 == registered.record_sha256
    assert not {'species','assembly'}.intersection(registered.to_dict())
    print('TRAIN', json.dumps(dict(registration=registered.resource_id, registration_sha=registered.record_sha256,
        source_sha=registered.source_sha256, revision=revision.revision_id, run=run.run_id, step=step.step_id,
        accepted_step_sha=revision.outputs[0].accepted_step_sha256, manifest_sha=step.result['manifest_sha256'],
        model_sha=step.result['model_sha256'], resource_id=resource['id'], coordinates=['human','hg38'],
        settings=manifest['training']['parameters']), sort_keys=True))
    model.tool = EMBED
    return app, registered, model, resource, executed


def choose(app, question, name, argument, value, *, generation=1):
    options = [o for o in question.clarification_choices if o['argument']==argument and o.get('value')==value]
    assert len(options) == 1, question.to_dict()
    return app.submit_turn('session', name, '', expected_generation=generation,
        clarification_choice=dict(question_turn_id=question.turn_id, handle=options[0]['handle']))



def state_and_question(app, outcome):
    state = app._application.sessions.load('session')
    interaction = state.interactions[-1]
    assert interaction.turn_id == outcome.turn_id
    result = interaction.admitted['preparation_result']
    requirements = [dict(argument=r['argument'], port=r['port'], kind=r['kind'],
                         choices=list(r.get('choices', ())), offers=len(r.get('offers', ())))
                    for r in result['requirements']]
    print(outcome.turn_id, json.dumps(dict(status=result['status'], requirements=requirements,
        candidate_id=interaction.preparation['candidate_id'], generation=state.generation, turns=len(state.turns))))
    return state, interaction, requirements


def submit_embedding(app, **kwargs):
    return app.submit_turn('session', 'embed', '用这个微调好的模型提取一下cell embedding。',
                           expected_generation=1, **kwargs)


@pytest.mark.parametrize('planned_dataset,planned_model', [(True,True),(False,True),(False,False)])
def test_training_reuses_source_and_model(lab, planned_dataset, planned_model):
    app, source, model, resource, executed = lab
    initial = app._application.sessions.load('session')
    training = app._application.run_store.load(initial.revisions[0].run_id).steps[0]
    assert initial.scientific_focus['dataset'][0]['resource_id'] == source.resource_id
    assert initial.scientific_focus['model'][0]['accepted']['manifest_sha256'] == training.result['manifest_sha256']
    model.use_dataset, model.use_model = planned_dataset, planned_model
    result = submit_embedding(app)
    assert result.status == 'failed' and len(executed) == 2, result.to_dict()
    # The diagnosis deliberately withholds numerical work only after resolution
    # reaches the real Executor and exposes its worker arguments.
    state, interaction, requirements = state_and_question(app, result)
    assert requirements == [] and interaction.admitted['preparation_result']['status'] == 'READY'
    step = executed[-1]['args']
    assert step['input_path'] == source.source_path
    assert step['trained_model_path'] == training.result['manifest_path']
    assert step['trained_model_sha256'] == training.result['manifest_sha256']
    assert step['model_resource_id'] == resource['id']
    assert (step['method'],step['species'],step['assembly']) == ('epiagent','human','hg38')
    assert not {'batch_size','learning_rate','warmup_steps','steps'}.intersection(step)
    assert sum('semantic_prompt_version' in p for p in model.calls)==2
    assert state.active_revision_id == initial.active_revision_id and state.generation == 1
    assert state.scientific_focus == initial.scientific_focus
    attempt = app._application.run_store.load(state.turn(result.turn_id).run_id)
    planned, = attempt.plan.steps
    model_refs = [planned.arguments[k] for k in ('trained_model_path','trained_model_sha256')]
    assert all(isinstance(ref, PriorOutputRef) for ref in model_refs)
    binding = model_refs[0].binding
    assert binding == model_refs[1].binding
    assert binding.run_id == initial.revisions[0].run_id
    assert binding.accepted_step_sha256 == initial.revisions[0].outputs[0].accepted_step_sha256
    print('EMBED_WORKER', json.dumps({k:v for k,v in step.items() if k not in ('output_dir','input_path','trained_model_path')}, sort_keys=True))

@pytest.mark.parametrize('lab', [True], indirect=True)
def test_source_declarations_survive_failed_training(lab):
    app, source, provider, resource, executed = lab
    state = app._application.sessions.load('session')
    assert state.generation == 0 and state.active_revision_id is None and not state.revisions
    recorded = [row for interaction in state.interactions
                for row in (interaction.admitted or {}).get('scientific_declarations', ())]
    assert any(row['source']['resource_id'] == source.resource_id and
               row['facts'] == {'species':'human', 'assembly':'hg38'} for row in recorded)
    provider.use_dataset, provider.use_model = False, False
    result = app.submit_turn('session','reuse-source','Use the same data with pretrained EpiAgent.',
        expected_generation=0, parameter_overrides=[dict(tool=EMBED, argument='method', value='epiagent')])
    assert result.status == 'failed' and len(executed) == 2, result.to_dict()
    args = executed[-1]['args']
    assert (args['input_path'], args['species'], args['assembly']) == (source.source_path,'human','hg38')
    assert args['model_resource_id'] == resource['id']
    assert 'trained_model_path' not in args
    assert app._application.sessions.load('session').active_revision_id is None


def test_explicit_historical_model_beats_current_model(lab):
    app, source, provider, resource, executed = lab
    state = app._application.sessions.load('session')
    historical, = state.revisions
    old, = historical.outputs
    old_model = app._application.run_store.load(historical.run_id).steps[0].result
    provider.tool = TRAIN
    second = app.submit_turn('session','second-model','Fine-tune a second EpiAgent model on the same dataset.',
        expected_generation=1, attachment_ids=[source.resource_id],
        parameter_overrides=[dict(tool=TRAIN, argument=key, value=value) for key,value in
                            dict(method='epiagent',steps=2,batch_size=8,learning_rate=0.0001,warmup_steps=1).items()])
    second = confirm_settings(app, second)
    assert second.status == 'succeeded', second.to_dict()
    current = app._application.sessions.load('session')
    assert current.scientific_focus['model'][0]['accepted']['manifest_sha256'] != old_model['manifest_sha256']
    provider.tool, provider.use_dataset, provider.use_model = EMBED, False, False
    result = app.submit_turn('session','historical','Use the first fine-tuned model with the original dataset.',
        expected_generation=2, selected_results=[dict(revision_id=historical.revision_id,
            output_name=old.name, accepted_step_sha256=old.accepted_step_sha256)])
    assert result.status == 'failed' and len(executed) == 3, result.to_dict()
    assert executed[-1]['args']['trained_model_sha256'] == old_model['manifest_sha256']
    assert executed[-1]['args']['input_path'] == source.source_path
    after = app._application.sessions.load('session')
    assert after.active_revision_id == second.revision_id
    assert after.scientific_focus['model'][0]['accepted']['manifest_sha256'] == old_model['manifest_sha256']
    assert len(after.revisions) == 2
    provider.use_model = True
    continuation = app.submit_turn('session', 'continue-historical', 'Use this model again.', expected_generation=2)
    assert continuation.status == 'failed' and len(executed) == 4, continuation.to_dict()
    assert executed[-1]['args']['trained_model_sha256'] == old_model['manifest_sha256']


def test_new_dataset_does_not_inherit_previous_source_coordinates(lab, tmp_path):
    app, previous, provider, _, executed = lab
    path = tmp_path/'new.h5ad'
    path.write_bytes(Path(previous.source_path).read_bytes())
    new = app.resources.register('second-scientific-dataset', path, input_type='h5ad',
        label='Independently registered input', session_id='session', attribution='SCI-2 fixture')
    assert new.source_sha256 == previous.source_sha256
    assert new.resource_id != previous.resource_id
    provider.use_dataset, provider.use_model = False, False
    result = submit_embedding(app, attachment_ids=[new.resource_id])
    _, interaction, requirements = state_and_question(app, result)
    assert {r['argument'] for r in requirements} == {'species'}
    assert len(executed) == 1
    selection, = interaction.admitted['scientific_selection']['dataset']
    assert selection['resource_id'] == new.resource_id


def test_current_source_remains_available_beyond_interpreter_offer_limit(lab, tmp_path):
    app, source, provider, _, executed = lab
    directory = tmp_path/'additional_sources'
    directory.mkdir()
    content = Path(source.source_path).read_bytes()
    for index in range(17):
        path = directory/f'{index}.h5ad'
        path.write_bytes(content)
        app.resources.register(f'additional-{index}', path, input_type='h5ad',
            label=path.name, session_id='session', attribution='SCI-2 fixture')
    provider.use_dataset, provider.use_model = False, False
    result = submit_embedding(app)
    assert result.status == 'failed' and len(executed) == 2, result.to_dict()
    _, interaction, requirements = state_and_question(app, result)
    assert not requirements
    assert len(interaction.submission['scientific_source_inventory']) == 18
    assert executed[-1]['args']['input_path'] == source.source_path


@pytest.mark.parametrize(('ancestor_run', 'ancestor_function', 'advance'), [
    ('current', 'tl.paga', True),
    ('current', 'pl.paga', False),
    ('historical', 'tl.paga', False),
])
def test_plot_focus_only_advances_with_new_science_in_the_same_run(monkeypatch, ancestor_run,
                                                                  ancestor_function, advance):
    from types import SimpleNamespace as View
    from agent.application import scientific_context
    from agent.orchestration.registry import build_default_tool_registry

    def binding(run, step, port):
        return View(run_id=run, step_id=step, source_port=port, tool_name='run_scanpy',
                    to_dict=lambda: dict(run_id=run, step_id=step, source_port=port))

    dataset, manifest = (binding('current', 'plot', port) for port in ('dataset', 'matrix'))
    dependency = binding(ancestor_run, 'parent', 'dataset')
    output, revision = View(run_id='current'), View(run_id='current', turn_id='turn')
    result = dict(contract_version='native-scanpy-matrix.v1', function_name='scanpy.pl.paga',
                  matrix_path='result.h5ad', result_slots=['uns.paga'])
    plot = View(step_id='plot', tool_name='run_scanpy', result=result,
                resolved_arguments={'function_name': 'pl.paga'})
    parent = View(step_id='parent', tool_name='run_scanpy', attempt_count=1,
                  resolved_arguments={'function_name': ancestor_function})
    run = View(steps=[parent, plot], plan=View(steps=[
        View(step_id='parent', depends_on=(), arguments={}, tool_name='run_scanpy'),
        View(step_id='plot', depends_on=('parent',), arguments={}, tool_name='run_scanpy')]))
    sessions = View(_application=View(registry=build_default_tool_registry(), run_store=View(load=lambda _: run)))
    previous = [scientific_context.accepted(dependency)]
    state = View(interactions=[], scientific_focus={'dataset': previous})
    monkeypatch.setattr(scientific_context, 'accepted_objects',
                        lambda *_: View(items=lambda: [(output, (manifest, (manifest, dataset, dependency)))]))
    monkeypatch.setattr(scientific_context, 'role_for', lambda *_: 'dataset')
    assert scientific_context.revision_focus(sessions, state, revision)['dataset'] == (
        [scientific_context.accepted(dataset)] if advance else previous)


def test_maximal_coordinate_output_does_not_record_an_empty_grouping_role(monkeypatch):
    from types import SimpleNamespace as View
    from agent.application import scientific_context
    from agent.orchestration.registry import build_default_tool_registry

    def binding(step):
        return View(run_id='run', step_id=step, source_port='dataset', tool_name='run_scanpy',
                    to_dict=lambda: dict(run_id='run', step_id=step))

    grouping, coordinates = binding('leiden'), binding('umap')
    registry = build_default_tool_registry()
    steps = {
        'leiden': ('tl.leiden', 'obs.leiden', ()),
        'umap': ('tl.umap', 'obsm.X_umap', ('leiden',)),
    }
    run = View(
        steps=[View(step_id=step, tool_name='run_scanpy', resolved_arguments={'function_name': function},
                    result=dict(contract_version='native-scanpy-matrix.v1', function_name='scanpy.' + function,
                                result_slots=[slot], matrix_path=step + '.h5ad'))
               for step, (function, slot, _) in steps.items()],
        plan=View(steps=[View(step_id=step, tool_name='run_scanpy', depends_on=dependencies, arguments={})
                         for step, (_, _, dependencies) in steps.items()]))
    sessions = View(_application=View(registry=registry, run_store=View(load=lambda _: run)))
    revision = View(run_id='run', turn_id='turn')
    state = View(interactions=[], scientific_focus={
        'dataset': [{'resource_id': 'old'}], 'grouping': [{'resource_id': 'old'}]})
    publications = [(View(run_id='run'), (item, (item,))) for item in (grouping, coordinates)]
    monkeypatch.setattr(scientific_context, 'accepted_objects', lambda *_: View(items=lambda: publications))
    monkeypatch.setattr(scientific_context, 'role_for',
                        lambda ref, *_: 'grouping' if ref is grouping else 'representation')

    focus = scientific_context.revision_focus(sessions, state, revision)
    assert focus == {role: [scientific_context.accepted(coordinates)]
                     for role in ('dataset', 'representation')}
