"""Exact answers may retransmit only their question's neutral staged catalog.

Genuine B2 shape: a treatment was selected earlier; a later upload/recheck
offers only a new control. Web keeps that control staged on the exact click.
"""
from dataclasses import replace
from pathlib import Path

import pytest

from agent.application.local_resources import source_view

from agent.application import ResearchAgentApplication, preparation_state as owner
from agent.application.session_state import Interaction, SessionConflictError
from agent.schemas.orchestration import _serialize
from test_preparation_owner_contracts import Model, setup


def pending(tmp_path, *, extra=False):
    model=Model();app,executor=setup(tmp_path,model)
    resources={}
    # Deliberately equal bytes: source identities must not collapse by hash.
    for name in ('treatment','control','unused') if extra else ('treatment','control'):
        path=tmp_path/(name+'.bedgraph');path.write_text('chr1\t0\t10\t1\n')
        resources[name]=app.resources.register(name,path,input_type='attachment',label=name,
            session_id='session',attribution='Independent controlled source identity')
    first=app.submit_turn('session','task','Compare these tracks.',expected_generation=0,
        registered_input=app.resources.compose_group([resources['treatment'].resource_id],attachment_candidates=True))
    assert first.status=='clarification',first.to_dict()
    staged=[resources['control'].resource_id]
    if extra:staged.append(resources['unused'].resource_id)
    checked=app.submit_turn('session','recheck','',expected_generation=0,
        resume_task_id=first.preparation_task_id,attachment_ids=staged)
    assert checked.status=='clarification',checked.to_dict()
    assert not executor.plans and not app._application.sessions.load('session').turns
    return app,model,executor,resources,checked,staged


@pytest.mark.parametrize('extra',[False,True])
def test_web_shaped_staged_answer_keeps_exact_original_and_new_source(tmp_path,extra):
    app,model,executor,resources,checked,staged=pending(tmp_path,extra=extra)
    before=app._application.sessions.load('session')
    question=before.interactions[-1]
    offered=question.submission['registered_input']
    assert offered['attachment_candidates'] and 'roles' not in offered
    assert offered['members'][0]['resource_id']==resources['control'].resource_id
    assert before.current_task['operations'][0]['sources'][0]['input_name']=='source.'+resources['treatment'].resource_id
    choice=next(c for c in checked.clarification_choices if c.get('source_input') and c['label']=='control')
    calls=len(model.calls)
    result=app.submit_turn('session','answer','',expected_generation=0,attachment_ids=staged,
        clarification_choice=dict(question_turn_id='recheck',handle=choice['handle']))
    assert result.error.code=='TEST_SCIENCE_WITHHELD',result.to_dict()
    state=app._application.sessions.load('session')
    assert state.interactions[:-1]==before.interactions
    assert state.interactions[-1].submission['registered_input']==offered
    answer=state.interactions[-1].preparation['answers'][0]
    assert answer['value']['component']['member']['resource_id']==resources['control'].resource_id
    assert all('candidate_id' not in i.preparation for i in state.interactions)
    assert len({i.preparation['task_id'] for i in state.interactions})==1
    args=executor.plans[0].steps[0].arguments
    assert args['input_path']==resources['treatment'].source_path
    assert args['control_path']==resources['control'].source_path
    assert resources['control'].source_sha256==resources['treatment'].source_sha256
    assert resources['control'].source_path!=resources['treatment'].source_path
    assert sum('turn_schema_version' in c for c in model.calls)==1
    assert sum('semantic_prompt_version' in c for c in model.calls)==1
    assert not model.calls[calls:]
    assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session')==state



@pytest.mark.parametrize("change", ["unoffered", "wrong_question", "changed_bytes", "wrong_setting"])
def test_changed_selection_cannot_redirect_a_staged_answer(tmp_path, change):
    app, model, executor, resources, question, staged = pending(tmp_path, extra=True)
    before = app._application.sessions.load("session")
    choice = next(c for c in question.clarification_choices if c.get("label") == "control")
    selection = dict(question_turn_id=question.turn_id, handle=choice["handle"])
    extra = {}
    if change == "changed_bytes":
        Path(resources["control"].source_path).write_text("changed")
    elif change == "wrong_setting":
        extra["parameter_overrides"] = [dict(step_id="unknown",tool="run_macs3",native_function="bdgcmp",
                                              argument="kwargs",value={})]
    elif change == "wrong_question":
        selection["question_turn_id"] = "task"
    else:
        selection["handle"] = "spp.foreign.0"
    result = app.submit_turn("session", "answer", "", expected_generation=0,
        clarification_choice=selection, **extra)
    assert result.status == "failed", result.to_dict()
    after = app._application.sessions.load("session")
    assert not after.turns and not executor.plans
    assert after.interactions[:-1] == before.interactions
