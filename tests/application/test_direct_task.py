"""End-to-end scientific operations with scripted, network-free model decisions."""

import json
from threading import Barrier

from agent.application import InteractiveAgentApplication
from agent.application.turn_context import revision_results
from agent.orchestration.registry import ToolRegistry, ToolSpec
from agent.orchestration.executor import PlanExecutor
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import AgentPlan, PlanStep, StepStatus, StepOutputRef
from agent.schemas.orchestration import _serialize
from test_cell_concatenation import datasets
from test_structured_interaction import PROFILE


def operand(target, kind, **value):
    return dict(target=target, source=dict(kind=kind, **value))


def file_input(handle, port='dataset'):
    return operand(port, 'input', input=handle)


def operation(key, tool, *args):
    return dict(step_id=key, tool=tool, sources=list(args), control_dependencies=[])


def product(key, field='dataset'):
    return dict(step_id=key, product=field, name=key, use=[])


def edit(steps=(), products=(), changes=(), remove=(), order=()):
    return dict(
        kind='edit',
        objective=None,
        steps=steps,
        changes=changes,
        remove=remove,
        order=order,
        omit=[],
        products=products,
    )


class Script:
    model_id = PROFILE.model_id

    def __init__(self):
        self.calls = []
        self.replies = []
        self.files = []
        self.history = []
        self.target = 'inspect_scATAC'

    def complete(self, *, prompt, response_schema):
        request = json.loads(prompt)
        self.calls.append(request)
        if 'turn_schema_version' in request:
            d = request['dialogue']
            self.files = d.get('current_turn_sources', [])
            self.history = [f['source'] for f in d.get('session_files', [])]
            decision = dict(
                kind='execute_plan',
                target=self.target,
                candidates=[self.target],
                input_files=self.files + self.history,
                input_results=[],
            )
            if hasattr(self, 'inspect') and 'object_details' not in request:
                decision = dict(kind='inspect_capabilities', requests=self.inspect)
            elif hasattr(self, 'select'):
                decision.update(self.select(d))
            elif d.get('current_task'):
                decision.update(kind='update_task', task_id=d['current_task']['task_id'])
            reply = dict(turn_schema_version=1, language='en', decision=decision)
        elif 'semantic_prompt_version' in request:
            reply = dict(schema_version=4, decision=self.proposal())
        elif getattr(self, 'fail_response', False):
            raise RuntimeError('Simulated provider interruption')
        else:
            reply = dict(
                language='en',
                support='supported',
                paragraphs=[
                    dict(kind='limitation', text='This was a small fixture.', citations=[], comparisons=[])
                ],
            )
            evidence = request.get('evidence', {})
            claims = evidence.get('claims', ())
            claim = next((c for c in claims if c['field'] in ('n_cells','scaled','quotient')), None)
            if claim:
                label = claim.get('semantics', {}).get('label', claim['field'])
                reply['paragraphs'].insert(0, dict(kind='finding', text=f"{label} = {claim['value']}.",
                    citations=[claim['claim_id']], comparisons=[]))
            if 'summary' in response_schema['properties']:
                reply['summary'] = []
            if 'recommendations' in response_schema['properties']:
                reply['recommendations'] = []
        self.replies.append(reply)
        return json.dumps(reply)

    def close(self):
        pass


def service(root, model, registry=None):
    return InteractiveAgentApplication(
        root / 'workspace',
        approved_source_roots=(root,),
        registry=registry,
        model_profiles=(PROFILE,),
        default_profile_id=PROFILE.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}),
    )


def test_independent_inspections_and_append_after_restart(tmp_path):
    model = Script()
    app = service(tmp_path, model)
    app.create_session('session')
    paths = datasets(tmp_path, ['ab', 'bc'])
    ids = [
        app.resources.register(
            f'sample{i}',
            p,
            input_type='h5ad',
            label=f'Cells {i}',
            session_id='session',
            attribution='synthetic',
        ).resource_id
        for i, p in enumerate(paths)
    ]

    def inspect(name, handle):
        return operation(name, model.target, file_input(handle))

    model.proposal = lambda: dict(
        kind='plan',
        steps=[inspect(k, h) for k, h in zip(('left', 'right'), model.files)],
        products=[product('left', 'n_cells'), product('right', 'n_features')],
    )
    first = app.submit_turn(
        'session',
        'first',
        'Inspect both matrices.',
        expected_generation=0,
        attachment_ids=ids,
        registered_input=app.resources.compose_group(ids, attachment_candidates=True),
    )
    assert first.status == 'succeeded', first.to_dict()
    session = app._application.sessions.load('session')
    task = session.current_task
    assert [o['step_id'] for o in task['operations']] == ['left', 'right']
    assert [o['sources'][0]['input_name'] for o in task['operations']] == model.files
    assert [o['results'][0] for o in task['operations']] == [
        g['handle'] for g in revision_results(app._application.sessions, session, session.results[0])
    ]
    run = app._application.run_store.load(first.run_id)
    assert [step.resolved_arguments['path'] for step in run.steps] == paths
    assert not any(
        s in json.dumps(model.calls)
        for s in ('input_roles', 'required_roles', 'ctx.0', 'source.0', str(tmp_path))
    )
    app = service(tmp_path, model)
    model.proposal = lambda: edit(steps=[inspect('more', 'source.' + ids[1])], products=[product('more')])
    second = app.submit_turn('session', 'second', 'Inspect the second source again.', expected_generation=1)
    assert second.status == 'succeeded', second.to_dict()
    current = app._application.sessions.load('session')
    assert current.current_task['task_id'] == task['task_id']
    assert current.current_task['operations'][:2] == task['operations']
    assert current.results[0] == session.results[0]
    assert app._application.run_store.load(second.run_id).steps[0].resolved_arguments['path'] == paths[1]


def scale(count: int, factor: int):
    """Multiply counts by a scale factor."""
    return {'scaled': count * factor}


def calculation(key, **values):
    return operation(key, 'scale', *(operand(k, 'value', value=v) for k, v in values.items()))


def test_pending_edit_and_ui(tmp_path):
    model = Script()
    model.target = 'scale'
    registry = ToolRegistry((ToolSpec.from_callable(scale, results={'scaled': (int, 'Scaled count')}),))
    app = service(tmp_path, model, registry)
    app.create_session('session')
    model.proposal = lambda: dict(
        kind='plan',
        steps=[
            calculation('kept', count=2, factor=4),
            calculation('pending', count=5),
            calculation('drop', count=1),
        ],
        products=[product(k, 'scaled') for k in ('kept', 'pending', 'drop')],
    )
    first = app.submit_turn('session', 'initial', 'Calculate using these settings.', expected_generation=0)
    assert first.status == 'clarification', first.to_dict()
    task = app._application.sessions.load('session').current_task
    assert [op['status'] for op in task['operations']] == ['succeeded', 'pending', 'pending']
    assert app._application.run_store.load(first.run_id).steps[0].result['scaled'] == 8
    model.inspect = [dict(operation='pending'),dict(tool='scale',function=None)]
    model.proposal = lambda: edit(
        steps=[calculation('insert', count=3, factor=6)],
        products=[product('insert', 'scaled')],
        remove=['drop'],
        order=['insert', 'pending', 'kept'],
        changes=[
            dict(
                step_id='pending',
                sources=[operand('count', 'value', value=7)],
                clear=[],
                control_dependencies=None,
            )
        ],
    )
    question = app.submit_turn(
        'session',
        'edit',
        'Use seven for the pending count, drop the last and add three times six.',
        expected_generation=1,
    )
    assert question.status == 'clarification', question.to_dict()
    detail, = model.calls[-3]['object_details']
    assert detail['step_id'] == 'pending' and detail['sources'][0]['value'] == 5
    assert detail['missing'][0]['argument'] == 'factor'
    assert 'scale' in model.calls[-3]['details']['tools']
    changed = app._application.sessions.load('session').current_task
    assert changed['operations'][-1] == task['operations'][0]
    assert changed['operations'][1]['sources'][0]['value'] == 7
    assert [p['step_id'] for p in changed['products']] == ['kept', 'pending', 'insert']
    assert app._application.run_store.load(question.run_id).steps[0].result['scaled'] == 18
    app = service(tmp_path, model, registry)
    assert changed == app._application.sessions.load('session').current_task
    (option,) = question.clarification_choices
    calls = len(model.calls)
    final = app.submit_turn(
        'session',
        'ui',
        '',
        expected_generation=2,
        clarification_choice=dict(question_turn_id='edit', handle=option['handle']),
        parameter_overrides=[dict(tool='scale', argument='factor', value=3, step_id='pending')],
    )
    assert not any('turn_schema_version' in v or 'semantic_prompt_version' in v for v in model.calls[calls:])
    assert final.status == 'succeeded', final.to_dict()
    completed = app._application.sessions.load('session').current_task
    assert [op['step_id'] for op in completed['operations']] == ['insert', 'pending', 'kept']
    assert all(op['status'] == 'succeeded' for op in completed['operations'])
    assert completed['operations'][1]['settings']['factor']['value'] == 3
    run = app._application.run_store.load(final.run_id)
    assert len(run.steps) == 1 and run.steps[0].result['scaled'] == 21
    assert not any(
        'candidate' in i.preparation or 'previous' in i.preparation
        for i in app._application.sessions.load('session').interactions
    )


def test_overlap_and_dependency_order():
    barrier = Barrier(2, timeout=10)
    observed = []

    def add(number: int):
        """Increment supplied number."""
        if number < 3:
            barrier.wait()
        else:
            assert 2 in observed
        observed.append(number)
        return {'total': number + 1}

    registry = ToolRegistry((ToolSpec.from_callable(add, results={'total': (int, 'One more')}),))
    result = PlanExecutor(registry).execute(
        AgentPlan(
            'p',
            'r',
            'parallel',
            (
                PlanStep('a', 'add', dict(number=1)),
                PlanStep('b', 'add', dict(number=2)),
                PlanStep('child', 'add', dict(number=StepOutputRef('b', 'total')), ('b',)),
            ),
        )
    )
    assert [s.status for s in result.step_results] == [StepStatus.SUCCEEDED] * 3
    assert result.step_results[-1].result['total'] == 4


def test_ordered_prior_file_current_upload_and_materialized_products(tmp_path, monkeypatch):
    import anndata
    from agent.tools import _native_process
    from agent.tools.analysis.cell_concatenation import TOOL

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    model = Script()
    model.target = TOOL
    app = service(tmp_path, model)
    app.create_session('session')
    paths = datasets(tmp_path, ['ab', 'bc', 'bd', 'ac', 'ab'])
    ids = [
        app.resources.register(
            f'matrix{i}',
            p,
            input_type='h5ad',
            label=f'Sample {i}',
            session_id='session',
            attribution='synthetic',
        ).resource_id
        for i, p in enumerate(paths)
    ]

    def submit(turn, files, generation, **kwargs):
        return app.submit_turn(
            'session',
            turn,
            'Combine these matrices in the specified order.',
            expected_generation=generation,
            attachment_ids=files,
            registered_input=app.resources.compose_group(files, attachment_candidates=True),
            **kwargs,
        )

    model.select = lambda d: dict(input_files=model.files[:2])
    model.proposal = lambda: dict(
        kind='plan',
        steps=[operation('pair', TOOL, *(file_input(h, 'datasets') for h in model.files[:2]))],
        products=[product('pair')],
    )
    first = submit('pair', ids[:3], 0, parameter_overrides=[dict(step_id='pair', tool=TOOL, argument='join', value='inner')])
    assert first.status == 'succeeded', first.to_dict()
    sessions = app._application.sessions
    pair = sessions.load('session').current_task['operations'][0]['results'][0]
    previous = 'source.' + ids[2]
    model.select = lambda d: dict(
        input_files=[previous, *model.files], input_results=[pair], candidates=[TOOL, 'inspect_scATAC']
    )
    model.proposal = lambda: dict(
        kind='plan',
        steps=[
            operation('check', 'inspect_scATAC', file_input(model.files[1])),
            operation(
                'merged',
                TOOL,
                file_input(previous, 'datasets'),
                file_input(model.files[0], 'datasets'),
                operand('datasets', 'context', handle=pair),
                operand('datasets', 'step_port', step='check', source_port='dataset'),
            ),
        ],
        products=[product('merged')],
    )
    question = submit('mixed', ids[3:], 1)
    assert question.status == 'clarification', question.to_dict()
    state = sessions.load('session')
    check, merged = state.current_task['operations']
    assert check['status'] == 'succeeded' and check['results']
    assert merged['status'] == 'pending' and merged['sources'][-1]['step_id'] == 'check'
    calls = len(model.calls)
    app = service(tmp_path, model)
    outer = next(c for c in question.clarification_choices if c.get('value') == 'outer')
    done = app.submit_turn(
        'session',
        'join',
        '',
        expected_generation=state.generation,
        clarification_choice=dict(question_turn_id='mixed', handle=outer['handle']),
    )
    assert done.status == 'succeeded', done.to_dict()
    assert not any('turn_schema_version' in r or 'semantic_prompt_version' in r for r in model.calls[calls:])
    (step,) = app._application.run_store.load(done.run_id).steps
    (old,) = app._application.run_store.load(first.run_id).steps
    assert list(step.resolved_arguments['input_paths']) == [
        paths[2],
        paths[3],
        old.result['matrix_path'],
        paths[4],
    ]
    assert anndata.read_h5ad(step.result['matrix_path']).obs.study.tolist() == ['s2', 's3', 's0', 's1', 's4']
    assert sessions.load('session').current_task['operations'][0] == check
    state = sessions.load('session')
    edited = app.submit_turn('session', 'change', '', expected_generation=state.generation,
        rerun_revision_id=done.revision_id,
        parameter_overrides=[dict(step_id='merged', tool=TOOL, argument='join', value='inner')])
    assert edited.status == 'succeeded', edited.to_dict()
    changed, = app._application.run_store.load(edited.run_id).steps
    assert changed.resolved_arguments['input_paths'] == step.resolved_arguments['input_paths']
    assert changed.resolved_arguments['join'] == 'inner'
    live = app._application.sessions.load('session')
    revised, = live.current_task['operations']
    members = [s for s in revised['sources'] if s['target_port'] == 'datasets']
    assert [s.get('input_name') or s['binding']['object_id'] for s in members] == [
        previous, 'source.' + ids[3], pair, 'source.' + ids[4]]
    assert state.current_task == live.tasks[state.active_task_id]
    assert anndata.read_h5ad(changed.result['matrix_path']).obs.study.tolist() == ['s2','s3','s0','s1','s4']

    model.target = 'inspect_scATAC'
    model.select = lambda d: dict(input_files=[], input_results=[])
    model.proposal = lambda: dict(kind='plan',steps=[operation('read','inspect_scATAC')],
                                  products=[product('read','n_cells')])
    question = app.submit_turn('session','choose','Let me choose a previous matrix to inspect.',
                               expected_generation=live.generation)
    assert question.status == 'clarification', question.to_dict()
    option, = [c for c in question.clarification_choices if c.get('choice_identity') == pair]
    calls = len(model.calls)
    chosen = app.submit_turn('session','read','',expected_generation=live.generation,
                              clarification_choice=dict(question_turn_id='choose', handle=option['handle']))
    assert chosen.status == 'succeeded', chosen.to_dict()
    inspection, = app._application.run_store.load(chosen.run_id).steps
    assert inspection.resolved_arguments['path'] == old.result['matrix_path']
    assert inspection.result['n_cells'] == 2
    assert not any('turn_schema_version' in c or 'semantic_prompt_version' in c for c in model.calls[calls:])


def test_withdraw_all_before_reservation(tmp_path):
    model = Script()
    app = service(tmp_path, model)
    app.create_session('session')
    model.proposal = lambda: dict(
        kind='plan', steps=[operation('missing', model.target)], products=[product('missing')]
    )
    question = app.submit_turn('session', 'task', 'Inspect a dataset.', expected_generation=0)
    assert question.status == 'clarification'
    model.proposal = lambda: edit(remove=['missing'])
    result = app.submit_turn('session', 'stop', 'Withdraw this operation.', expected_generation=0)
    state = app._application.sessions.load('session')
    assert not state.turns
    assert not state.current_task['operations'] and not state.current_task['products'], result.to_dict()
    assert result.status == 'answered', result.to_dict()


import pytest


@pytest.mark.parametrize('retry_parent', [True, False])
def test_failure_success_and_unrelated_question(tmp_path, retry_parent):
    def ratio(count: int, divisor: int):
        """Divide the supplied count."""
        return {'quotient': count // divisor}

    model = Script()
    model.target = 'ratio'
    registry = ToolRegistry((ToolSpec.from_callable(ratio, results={'quotient': (int, 'Quotient')}),))
    app = service(tmp_path, model, registry)
    app.create_session('session')
    count = operand('count', 'value', value=10)
    valid = operand('divisor', 'value', value=2)
    model.proposal = lambda: dict(
        kind='plan',
        steps=[
            operation('bad', 'ratio', count, operand('divisor', 'value', value=0)),
            operation('child', 'ratio', operand('count', 'step_port', step='bad', source_port='quotient'), valid),
            operation('ok', 'ratio', count, valid),
            operation('missing', 'ratio', count),
        ],
        products=[product(k, 'quotient') for k in ('bad', 'child', 'ok', 'missing')],
    )
    model.fail_response = not retry_parent
    initial = app.submit_turn('session', 'start', 'Calculate all ratios.', expected_generation=0)
    assert initial.status == 'failed' and initial.error, initial.to_dict()
    assert initial.error.code != 'INTERACTIVE_APPLICATION_FAILED'
    if model.fail_response:
        assert initial.response.error, initial.to_dict()
        model.fail_response = False
    state = app._application.sessions.load('session')
    bad, child, ok, missing = state.current_task['operations']
    assert bad['status'] == 'failed' and bad['failure']
    assert child['status'] == 'pending' and tuple(child['waiting_for']) == ('bad',)
    assert ok['status'] == 'succeeded' and ok['results']
    assert missing['status'] == 'pending'
    assert initial.result_actions and initial.result_actions["details"] == initial.revision_id
    evidence = model.calls[-1]["evidence"]
    assert any(c["field"] == "quotient" and c["value"] == 5 for c in evidence["claims"])
    by_id = {op["step_id"]: op for op in evidence["task"]["operations"]}
    assert by_id["missing"]["missing"] and by_id["bad"]["failure"] == bad["failure"]
    assert by_id["ok"]["results"] == list(ok["results"]) and by_id["child"]["waiting_for"] == ["bad"]
    run = app._application.run_store.load(initial.run_id)
    assert {s.step_id for s in run.plan.steps} == {'bad', 'ok', 'child'}
    assert next(s for s in run.steps if s.step_id == 'ok').result['quotient'] == 5
    question, = initial.clarification_choices
    calls = len(model.calls)
    app = service(tmp_path, model, registry)
    done = app.submit_turn('session', 'answer', '', expected_generation=state.generation,
        clarification_choice=dict(question_turn_id='start', handle=question['handle']),
        parameter_overrides=[dict(tool='ratio', argument='divisor', value=5, step_id='missing')])
    assert done.status == 'succeeded', done.to_dict()
    assert not any('turn_schema_version' in v or 'semantic_prompt_version' in v for v in model.calls[calls:])
    assert [s.step_id for s in app._application.run_store.load(done.run_id).steps] == ['missing']
    state = app._application.sessions.load('session')
    assert state.current_task['operations'][:3] == (bad, child, ok)
    if retry_parent:
        model.proposal = lambda: edit(changes=[
            dict(step_id='bad', sources=[valid], clear=[], control_dependencies=None)])
        fixed = app.submit_turn('session', 'retry', 'Retry the failed division with divisor two and its child.',
                                expected_generation=state.generation)
        assert fixed.status == 'succeeded', fixed.to_dict()
        run = app._application.run_store.load(fixed.run_id)
        assert [(s.step_id, s.result['quotient']) for s in run.steps] == [('bad', 5), ('child', 2)]
        updated = app._application.sessions.load('session').current_task
        assert updated['task_id'] == state.current_task['task_id']
        assert updated['operations'][2:] == state.current_task['operations'][2:]
        assert all(op['status'] == 'succeeded' for op in updated['operations'])
        return
    model.proposal = lambda: edit(changes=[
        dict(step_id='child', sources=[count], clear=[], control_dependencies=None)])
    fixed = app.submit_turn('session', 'replace', 'Use count ten directly in the child.',
                            expected_generation=state.generation)
    assert fixed.status == 'succeeded', fixed.to_dict()
    step, = app._application.run_store.load(fixed.run_id).steps
    assert step.step_id == 'child' and step.result['quotient'] == 5


def test_replace_unavailable_operand_before_resolution(tmp_path, monkeypatch):
    from pathlib import Path
    from agent.tools import _native_process
    from agent.tools.analysis.cell_concatenation import TOOL

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    model = Script()
    model.target = TOOL
    app = service(tmp_path, model)
    app.create_session('session')
    paths = datasets(tmp_path, ['ab', 'bc', 'ac'])
    ids = [app.resources.register(f'cells{i}', p, input_type='h5ad', label=f'Cells {i}',
           session_id='session', attribution='synthetic').resource_id for i, p in enumerate(paths)]
    old, keep, new = ['source.' + key for key in ids]
    model.select = lambda d: dict(input_files=[old, keep])
    model.proposal = lambda: dict(kind='plan', steps=[operation('merge', TOOL,
        file_input(old, 'datasets'), file_input(keep, 'datasets'))], products=[product('merge')])
    initial = app.submit_turn('session', 'initial', 'Combine these matrices.', expected_generation=0,
        attachment_ids=ids[:2], registered_input=app.resources.compose_group(ids[:2], attachment_candidates=True))
    assert initial.status == 'clarification', initial.to_dict()
    Path(paths[0]).unlink()
    app = service(tmp_path, model)
    model.select = lambda d: dict(input_files=[new, keep], kind='update_task', task_id=d['current_task']['task_id'])
    model.proposal = lambda: edit(changes=[dict(step_id='merge', clear=[], control_dependencies=None,
        sources=[file_input(new, 'datasets'), file_input(keep, 'datasets'), operand('join', 'value', value='inner')])])
    result = app.submit_turn('session', 'replace', 'Replace first matrix and use inner join.',
                             expected_generation=0)
    assert result.status == 'succeeded', result.to_dict()
    task = app._application.sessions.load('session').current_task
    assert old not in json.dumps(_serialize(task))
    step, = app._application.run_store.load(result.run_id).steps
    assert step.step_id == 'merge' and list(step.resolved_arguments['input_paths']) == [paths[2], paths[1]]


def test_waiting_consumer_uses_accepted_scalar_after_restart(tmp_path):
    model = Script()
    model.target = 'scale'
    registry = ToolRegistry((ToolSpec.from_callable(scale, results={'scaled': (int, 'Scaled count')}),))
    app = service(tmp_path, model, registry)
    app.create_session('session')
    model.proposal = lambda: dict(kind='plan',
        steps=[calculation('first', count=3, factor=4),
               operation('second', 'scale', operand('count', 'step_port', step='first', source_port='scaled'))],
        products=[product('second', 'scaled')])
    first = app.submit_turn('session', 'calculate', 'Multiply by four and ask for the second factor.', expected_generation=0)
    assert first.status == 'clarification', first.to_dict()
    state = app._application.sessions.load('session')
    producer, consumer = state.current_task['operations']
    assert producer['status'] == 'succeeded' and consumer['status'] == 'pending'
    choice, = first.clarification_choices
    model.select = lambda d: dict(kind='execute_plan')
    model.proposal = lambda: dict(kind='plan', steps=[calculation('first', count=8, factor=5)],
                                  products=[product('first','scaled')])
    other = app.submit_turn('session', 'other', 'Separately multiply eight by five.', expected_generation=state.generation)
    assert other.status == 'succeeded', other.to_dict()
    state = app._application.sessions.load('session')
    assert state.active_task_id != choice['task_id']
    app = service(tmp_path, model, registry)
    second = app.submit_turn('session', 'continue', '', expected_generation=state.generation,
        clarification_choice=dict(question_turn_id='calculate', handle=choice['handle']),
        parameter_overrides=[dict(tool='scale', step_id='second', argument='factor', value=2)])
    assert second.status == 'succeeded' and not second.response.error, second.to_dict()
    step, = app._application.run_store.load(second.run_id).steps
    assert step.step_id == 'second' and step.resolved_arguments['count'] == 12 and step.result['scaled'] == 24
    finished = app._application.sessions.load('session')
    assert finished.current_task['operations'][0] == producer
    model.select = lambda d: dict(kind='update_task',task_id=choice['task_id'])
    model.proposal = lambda: edit(changes=[dict(step_id='first', clear=[], control_dependencies=None,
        sources=[operand('factor','value',value=7)])])
    revised = app.submit_turn('session','revise','Change the first factor to seven and keep the doubling.',
                              expected_generation=finished.generation)
    assert revised.status == 'succeeded', revised.to_dict()
    steps = app._application.run_store.load(revised.run_id).steps
    assert [(s.step_id,s.result['scaled']) for s in steps] == [('first',21), ('second',42)]
    assert [op['origin']['run_id'] for op in app._application.sessions.load('session').current_task['operations']] == [
        first.run_id, second.run_id]
    assert app._application.run_store.load(other.run_id).steps[0].result['scaled'] == 40


@pytest.mark.parametrize('late', [False, True])
def test_damaged_input_is_local_and_can_be_replaced(tmp_path, monkeypatch, late):
    from pathlib import Path
    model = Script()
    app = service(tmp_path, model)
    app.create_session('session')
    paths = datasets(tmp_path, ['ab', 'bc', 'ac'])
    ids = [app.resources.register(f'sample{i}', p, input_type='h5ad', label=f'Sample {i}',
           session_id='session', attribution='synthetic').resource_id for i, p in enumerate(paths)]
    bad, good, replacement = ['source.' + key for key in ids]

    if late:
        executor = app._application.runtime.executor
        preflight = executor.preflight

        def drift(plan):
            result = preflight(plan)
            Path(paths[0]).write_bytes(b'damaged synthetic matrix')
            return result

        monkeypatch.setattr(executor, 'preflight', drift)

    def initial():
        if not late:
            Path(paths[0]).write_bytes(b'damaged synthetic matrix')
        child = operation('child', model.target, file_input(good))
        child['control_dependencies'] = ['damaged']
        return dict(kind='plan', steps=[operation('damaged', model.target, file_input(bad)),
            child, operation('independent', model.target, file_input(good))],
            products=[product(k, 'n_cells') for k in ('damaged', 'child', 'independent')])

    model.select = lambda d: dict(input_files=[bad, good])
    model.proposal = initial
    first = app.submit_turn('session', 'initial', 'Inspect the two inputs and repeat the second after the first.',
        expected_generation=0, attachment_ids=ids[:2],
        registered_input=app.resources.compose_group(ids[:2], attachment_candidates=True))
    state = app._application.sessions.load('session')
    broken, child, done = state.current_task['operations']
    assert broken['failure'] == 'LOCAL_RESOURCE_INTEGRITY_INVALID' and broken['status'] == 'failed'
    assert child['waiting_for'] == ('damaged',)
    assert done['status'] == 'succeeded' and done['results']
    assert first.error and first.error.code == broken['failure'], first.to_dict()
    run = app._application.run_store.load(done['run_id'])
    assert [s.step_id for s in run.steps] == ['independent']
    assert run.steps[0].result['n_cells'] > 0
    app = service(tmp_path, model)
    model.select = lambda d: dict(kind='update_task', task_id=d['current_task']['task_id'], input_files=[replacement])
    model.proposal = lambda: edit(changes=[dict(step_id='damaged', sources=[file_input(replacement)],
                                                  clear=[], control_dependencies=None)])
    repaired = app.submit_turn('session', 'repair', 'Replace the damaged matrix and retry its branch.',
                              expected_generation=state.generation)
    assert repaired.status == 'succeeded' and not repaired.response.error, repaired.to_dict()
    assert [s.step_id for s in app._application.run_store.load(repaired.run_id).steps] == ['damaged', 'child']
    current = app._application.sessions.load('session').current_task
    assert current['operations'][2] == done
    assert bad not in json.dumps(_serialize(current))


def test_result_edit_is_an_operation_before_reservation(tmp_path, monkeypatch):
    from agent.application import scientific_task
    model = Script()
    model.target = 'scale'
    registry = ToolRegistry((ToolSpec.from_callable(scale, results={'scaled': (int, 'Scaled count')}),))
    app = service(tmp_path, model, registry)
    sessions = app._application.sessions
    app.create_session('session')
    model.proposal = lambda: dict(kind='plan', steps=[
        calculation('base', count=3, factor=4),
        operation('next', 'scale', operand('count', 'step_port', step='base', source_port='scaled'),
                  operand('factor', 'value', value=2))],
        products=[product(k, 'scaled') for k in ('base', 'next')])
    first = app.submit_turn('session', 'initial', 'Multiply three by four and then by two.', expected_generation=0)
    assert first.status == 'succeeded' and not first.response.error
    before = sessions.load('session')
    calls = len(model.calls)
    original = scientific_task.reserve
    captured = []

    def inspect(state, interaction, plan, run_id):
        op, = state.current_task['operations']
        assert op['step_id'] == 'next' and op['status'] == 'pending' and 'run_id' not in op
        assert op['origin']['run_id'] == first.run_id
        binding, = [s['binding'] for s in op['sources'] if 'binding' in s]
        assert (binding['run_id'], binding['step_id']) == (first.run_id, 'base')
        assert [binding['object_id']] == list(before.current_task['operations'][0]['results'])
        captured.append(op)
        return original(state, interaction, plan, run_id)

    monkeypatch.setattr(scientific_task, 'reserve', inspect)
    amended = app.submit_turn('session', 'edit', '', expected_generation=before.generation,
        rerun_revision_id=first.revision_id,
        parameter_overrides=[dict(step_id='next', tool='scale', argument='factor', value=5)])
    assert amended.status == 'succeeded', amended.to_dict()
    assert len(captured) == 1 and len(model.calls) == calls
    step, = app._application.run_store.load(amended.run_id).steps
    assert step.result['scaled'] == 60 and step.resolved_arguments['count'] == 12
    assert sessions.load('session').tasks[before.active_task_id] == before.current_task
    assert app._application.run_store.load(first.run_id).steps[-1].result['scaled'] == 24
    monkeypatch.setattr(scientific_task, 'reserve', original)
    model.proposal = lambda: edit(steps=[calculation('extra', count=2, factor=7)],
                                  products=[product('extra', 'scaled')])
    follow = app.submit_turn('session', 'continue', 'Also multiply two by seven.',
                             expected_generation=sessions.load('session').generation)
    assert follow.status == 'succeeded', follow.to_dict()
    current = model.calls[calls]['dialogue']['current_task']
    public, = current['operations']
    ref, = [s for s in public['sources'] if 'handle' in s]
    assert ref['handle'] == before.current_task['operations'][0]['results'][0]
    assert ref['producer'] == 'base' and ref['source_port'] == 'scaled'
    assert public['settings']['factor'] == 5
    assert 'sha256' not in json.dumps(current) and str(tmp_path) not in json.dumps(model.calls)
    assert ref['handle'] in json.dumps(model.calls[calls+1]['research_context'])
    assert app._application.run_store.load(follow.run_id).steps[0].result['scaled'] == 14


def test_unavailable_product_is_local(tmp_path):
    model = Script()
    model.target = 'scale'
    registry = ToolRegistry((ToolSpec.from_callable(scale, results={'scaled': (int, 'Scaled count')}),))
    app = service(tmp_path, model, registry)
    app.create_session('session')
    model.proposal = lambda: dict(kind='plan', steps=[
        calculation('bad', count=1, factor=3),
        operation('dependent', 'scale', operand('count', 'step_port', step='bad', source_port='scaled'),
                  operand('factor', 'value', value=2)),
        calculation('good', count=9, factor=2)],
        products=[product('bad', 'unavailable'), product('good', 'scaled')])
    result = app.submit_turn('session', 'calculate', 'Scale the counts.', expected_generation=0)
    state = app._application.sessions.load('session')
    assert result.status == 'failed' and result.result_actions, result.to_dict()
    bad, child, good = state.current_task['operations']
    assert bad['failure'] == 'PLANNER_OUTPUT_INVALID'
    assert tuple(child['waiting_for']) == ('bad',)
    assert good['status'] == 'succeeded' and good['results']
    accepted, = app._application.run_store.load(result.run_id).steps
    assert accepted.step_id == 'good' and accepted.result['scaled'] == 18


def test_fastq_fragments_and_independent_inspection(tmp_path):
    model = Script()
    app = service(tmp_path, model)
    app.create_session('session')
    matrix, = datasets(tmp_path, ['ab'])
    ids = []
    for i, contents in enumerate([b'@read\nACGT\n+\nIIII\n'] * 4 + [b'chr1\t1\t5\tA\t1\n']):
        path = tmp_path / f'opaque-{i}'
        path.write_bytes(contents)
        ids.append(app.resources.register(f'raw{i}', path, input_type='attachment',
            label=f'File {i}', session_id='session', attribution='synthetic').resource_id)
    ids.append(app.resources.register('cells', matrix, input_type='h5ad', label='Cells',
        session_id='session', attribution='synthetic').resource_id)
    model.select = lambda d: dict(candidates=['inspect_scATAC', 'run_chromap', 'run_snapatac2'])
    model.proposal = lambda: dict(kind='plan', steps=[
        operation('map', 'run_chromap', operand('function_name', 'registered_choice', choice='map'),
                  *(file_input(model.files[i], port) for port, i in
                    [('read1', 2), ('read1', 0), ('read2', 3), ('read2', 1)])),
        operation('import', 'run_snapatac2', file_input(model.files[4]),
                  operand('function_name', 'registered_choice', choice='pp.import_fragments')),
        operation('inspect', 'inspect_scATAC', file_input(model.files[-1]))],
        products=[product('map', 'fragments'), product('import'), product('inspect', 'n_cells')])
    result = app.submit_turn('session', 'raw', 'Map, import and inspect separately.',
        expected_generation=0, attachment_ids=ids,
        registered_input=app.resources.compose_group(ids, attachment_candidates=True))
    state = app._application.sessions.load('session')
    assert result.status == 'clarification', result.to_dict()
    mapping, fragments, inspect = state.current_task['operations']
    assert [s.get('input_name') for s in mapping['sources'] if s['target_port']=='read1'] == [
        model.files[2], model.files[0]]
    assert {q['argument'] for q in mapping['missing']} >= {'reference_path', 'index_path'}
    reference, = [c for c in result.clarification_choices if c['argument']=='reference_path']
    assert reference['action']=='upload_source' and reference['step_id']=='map'
    assert fragments['missing'] and not fragments.get('failure')
    assert inspect['status'] == 'succeeded' and inspect['results']
    assert result.result_actions and [s.step_id for s in app._application.run_store.load(result.run_id).steps] == ['inspect']
    assert sum('semantic_prompt_version' in r for r in model.calls) == 1


def test_invalid_dependencies_do_not_block_an_independent_call(tmp_path):
    model = Script()
    model.target = 'scale'
    registry = ToolRegistry((ToolSpec.from_callable(scale, results={'scaled': (int, 'Scaled count')}),))
    app = service(tmp_path, model, registry)
    app.create_session('session')
    model.proposal = lambda: dict(kind='plan', steps=[
        *[dict(calculation(step, count=1, factor=2), control_dependencies=[parent])
          for step, parent in [('a', 'b'), ('b', 'a'), ('orphan', 'unknown')]],
        calculation('independent', count=3, factor=5)], products=[product('independent', 'scaled')])
    result = app.submit_turn('session', 'calculate', 'Scale the counts.', expected_generation=0)
    state = app._application.sessions.load('session')
    a, b, orphan, good = state.current_task['operations']
    assert a['failure'] == b['failure'] == 'INVALID_SEMANTIC_GRAPH'
    assert orphan['failure'] == 'UNKNOWN_DEPENDENCY'
    assert good['status'] == 'succeeded' and good['results']
    accepted, = app._application.run_store.load(result.run_id).steps
    assert accepted.step_id == 'independent' and accepted.result['scaled'] == 15


def test_historical_arguments_and_completed_conversational_edit(tmp_path):
    model = Script()
    model.target = 'scale'
    registry = ToolRegistry((ToolSpec.from_callable(scale, results={'scaled': (int, 'Scaled count')}),))
    app = service(tmp_path, model, registry)
    app.create_session('session')
    model.proposal = lambda: dict(kind='plan', steps=[
        calculation('first', count=2, factor=3),
        calculation('second', count=4, factor=5),
        operation('child', 'scale', operand('count', 'step_port', step='second', source_port='scaled'),
                  operand('factor', 'value', value=2))],
        products=[product(k, 'scaled') for k in ('first', 'second', 'child')])
    initial = app.submit_turn('session','initial','Scale two by three, four by five, and double the latter.',
                              expected_generation=0)
    assert initial.status == 'succeeded', initial.to_dict()
    old = app._application.sessions.load('session').current_task
    ids = [op['results'][0] for op in old['operations']]
    model.select = lambda d: dict(input_results=ids[:2])
    model.proposal = lambda: dict(kind='plan', steps=[
        operation(key, 'scale', operand('count', 'value', value=7),
                  operand('factor', 'parameter', handle=ids[i], argument='factor'))
        for key, i in [('left',1), ('right',0)]], products=[product(k,'scaled') for k in ('left','right')])
    repeated = app.submit_turn('session','again','Use the second and first factors, in that order, on seven.',
                               expected_generation=1)
    assert repeated.status == 'succeeded', repeated.to_dict()
    run = app._application.run_store.load(repeated.run_id)
    assert [s.resolved_arguments['factor'] for s in run.steps] == [5,3]
    assert [s.result['scaled'] for s in run.steps] == [35,21]
    app = service(tmp_path,model,registry)
    def select(d):
        group, = [g for g in d['result_groups'] if g['handle'] == ids[1]]
        assert group['task_id'] == old['task_id']
        return dict(kind='update_task',task_id=group['task_id'])
    model.select = select
    model.proposal = lambda: edit(changes=[dict(step_id='second', clear=[], control_dependencies=None,
        sources=[operand('factor','value',value=6)])])
    edited = app.submit_turn('session','adjust','Change the original second factor to six. Keep the doubling.',
                             expected_generation=2)
    assert edited.status == 'succeeded', edited.to_dict()
    state = app._application.sessions.load('session')
    assert state.tasks[old['task_id']] == old
    assert state.current_task['task_id'] != old['task_id']
    steps = app._application.run_store.load(edited.run_id).steps
    assert [(s.step_id,s.result['scaled']) for s in steps] == [('second',24),('child',48)]
    assert state.current_task['operations'][1]['sources'][0]['step_id'] == 'second'
    assert [s.result['scaled'] for s in app._application.run_store.load(initial.run_id).steps] == [6,20,40]
    assert model.calls[-1]['evidence']['task']['objective'] == old['objective']


def test_drift_at_acceptance_keeps_unrelated_publication(tmp_path, monkeypatch):
    from pathlib import Path
    from agent.application.sessions import AnalysisSessions
    model = Script()
    app = service(tmp_path,model)
    app.create_session('session')
    paths = datasets(tmp_path,['ab','bc'])
    ids = [app.resources.register(f'sample{i}', path, input_type='h5ad', label=f'Study {i}',
        session_id='session', attribution='fixture').resource_id for i,path in enumerate(paths)]
    model.proposal = lambda: dict(kind='plan',steps=[
        operation(key, model.target, file_input(handle)) for key,handle in zip(('changed','stable'),model.files)],
        products=[product(key,'n_cells') for key in ('changed','stable')])
    original = AnalysisSessions._record_result
    def drift(self,*args,**kwargs):
        Path(paths[0]).write_bytes(b'changed after scientific execution')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(AnalysisSessions,'_record_result',drift)
    result = app.submit_turn('session','inspect','Inspect the two studies.',expected_generation=0,
        attachment_ids=ids,registered_input=app.resources.compose_group(ids,attachment_candidates=True))
    assert result.status == 'failed', result.to_dict()
    sessions = app._application.sessions
    state = sessions.recover('session','inspect')
    failed, stable = state.current_task['operations']
    assert failed['failure'] == 'LOCAL_RESOURCE_INTEGRITY_INVALID' and not failed['results']
    assert stable['status'] == 'succeeded' and stable['results']
    assert {o.step_id for o in state.results[0].outputs} == {'stable'}
    assert state.results[0].outputs[0].identity == stable['results'][0]
