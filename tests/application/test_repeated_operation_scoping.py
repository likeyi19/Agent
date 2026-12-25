"""The operation is the scope for settings and files."""
import pytest
from agent.application.scientific_task import apply_proposal, set_value
from agent.application.session_state import SessionConflictError
from agent.orchestration.registry import build_default_tool_registry
from agent.orchestration.semantic_compiler import SemanticRequestInputSource


def test_edits_cannot_replace_completed_operation_or_renumber_pending_ones():
    registry=build_default_tool_registry()
    first=dict(step_id='first',tool_name='inspect_scATAC',status='succeeded',results=['result'],run_id='original')
    second=dict(step_id='repeat',tool_name='inspect_scATAC',status='pending',sources=[],control_dependencies=[])
    task=dict(operations=[first,second],products=[])
    proposal=dict(changes=[],remove=[],order=['repeat','first'],steps=[],products=[],omit=[],objective=None)
    apply_proposal(task,proposal,registry)
    assert task['operations']==[second,first] and first['results']==['result']
    for key in ('first','repeat'):
        change=dict(step_id=key,sources=[SemanticRequestInputSource('dataset','source.test')],
            clear=[],control_dependencies=None)
        if key=='first':
            with pytest.raises(SessionConflictError):
                apply_proposal(task,dict(proposal,changes=[change]),registry)
        else:
            apply_proposal(task,dict(proposal,changes=[change]),registry)
            assert second['sources'][0]['input_name']=='source.test'
    assert 'sources' not in first


def test_pending_setting_edit_preserves_unrelated_arguments():
    op=dict(sources=[dict(target_port='dataset',input_name='source.selected')],step_id='one')
    set_value(op,'kwargs',{'max_value':5,'zero_center':False},'original')
    set_value(op,'count_slot','X','original')
    set_value(op,'kwargs',8,'edit',member='max_value')
    assert op['settings']['kwargs']['value']=={'max_value':8,'zero_center':False}
    assert op['settings']['count_slot']['turn_id']=='original'
    assert op['sources']==[dict(target_port='dataset',input_name='source.selected')]
