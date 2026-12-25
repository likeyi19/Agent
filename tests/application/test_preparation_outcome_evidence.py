"""An old form is evidence of the earlier interaction, never the current task."""
import json
import pytest
pytestmark = pytest.mark.usefixtures("marker_options_fixture")
from agent.application.scientific_dialogue import explain_outcome
from agent.application.turn_decisions import Clarify
from agent.application.turns import TurnOutcome
from test_preparation_source_contracts import app_fixture
from test_response_contracts import OutcomeModel


def test_existing_field_offers_and_selected_answer_reach_generation(tmp_path,monkeypatch):
    app,model,executor,source,refs=app_fixture(tmp_path,monkeypatch)
    first=app.submit_turn('session','task','请注释人类数据。',expected_generation=0, input_sets=refs,
        attachment_ids=[source.resource_id],registered_input=app.resources.compose_group([source.resource_id],attachment_candidates=True))
    sessions=app._application.sessions
    state = sessions.load('session')
    pending, = state.current_task['operations']
    assert {r['argument'] for r in pending.get('missing',())} == {'group_column'}, (pending, first.to_dict())
    choice = next(c for c in first.clarification_choices if c.get('value') == 'other_groups')
    assert {c['value'] for c in first.clarification_choices} >= {'cellranger_graphclust','other_groups'}
    language=OutcomeModel()
    explain_outcome(sessions,'session',state.interactions[-1],
        TurnOutcome('clarify','clarification',Clarify('missing_parameter_value',(),True)),language)
    facts=language.calls[0]['evidence']['outcome']
    assert facts['task']['operations'][0]['missing'][0]['argument']=='group_column'
    assert str(tmp_path) not in json.dumps(facts)
    before = len(model.calls)
    app.submit_turn('session','field','',expected_generation=0,input_sets=refs,
        clarification_choice=dict(question_turn_id='task',handle=choice['handle']))
    current=sessions.load('session')
    assert current.interactions[0]==state.interactions[0]
    op, = current.current_task['operations']
    assert not op.get('missing') and len(model.calls)==before
    assert executor.plans[-1].steps[0].arguments['group_column']=='other_groups'
