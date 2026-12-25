"""Typed Session controls, display labels and source provenance."""
from dataclasses import replace
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.application.session_state import Interaction, SessionError, SessionConflictError
from agent.application.session_store import FileSessionStore
from agent.application import preparation_state as owner
from agent.orchestration.semantic_compiler import (
    SemanticPlanCandidate, SemanticPlanStep, ScientificRequirement,
)


def question_record(record, interaction, requirements):
    from agent.application.session_state import digest
    rows = [r if isinstance(r, dict) else r.to_dict() for r in requirements]
    return dict(record, requirements=rows, question_version=digest([
        record['task_id'], interaction.turn_id, record['task_version'], rows]))


def pending(store):
    interaction = Interaction('origin','Call peaks',None,0,dict(relations={},bases={}))
    record = dict(version=4, task_id='task',task_version=1)
    req = ScientificRequirement('task','peaks','call_scATAC_peaks',None,
                                'effective_genome_size','effective_genome_size','scalar')
    result = question_record(record, interaction, (req,))
    interaction = replace(interaction, status='clarification', preparation=result)
    store._update('session', lambda s: replace(s, interactions=(interaction,)))
    return interaction, req


def reply(origin, req, *, name='answer', value=100):
    token = owner.choices(origin)[0]['handle']
    interaction = Interaction(name,'',None,0,dict(relations={},bases={}), submission=dict(
        clarification_choice=dict(question_turn_id=origin.turn_id,handle=token),
        parameter_overrides=[dict(tool='call_scATAC_peaks',step_id='peaks',argument='effective_genome_size',value=value)]))
    return interaction, {req.requirement_id:value}


@pytest.fixture
def store(tmp_path):
    instance = FileSessionStore(tmp_path)
    instance.create('session')
    return instance


def test_query_output_inherits_query_declarations_but_depends_on_both_inputs():
    from agent.schemas import PlanStep, StepOutputRef, PriorOutputBinding, PriorOutputRef
    from agent.orchestration import build_default_tool_registry
    from agent.application.session_state import digest
    registry=build_default_tool_registry()
    accepted=PriorOutputBinding('accepted-run','inspect','inspect_scATAC','dataset',
        'raw_scatac_dataset.v1','a'*64,'b'*64,'c'*64,'accepted-file.v1')
    operations=(
        PlanStep('transfer','transfer_cell_labels',dict(
            reference_h5ad_path='/reference.h5ad',query_h5ad_path=PriorOutputRef(accepted,'input_path'))),
        PlanStep('consumer','inspect_scATAC',dict(path=StepOutputRef('transfer','annotation_path'))),
    )
    # Projection only: annotation_path is not an H5AD channel and this is not an
    # executable plan. The compiler's actual registered output lineage is tested.
    from agent.orchestration.preparation_dependencies import operation_sources, operation_dependencies
    token='accepted:'+digest(accepted.to_dict())
    assert operation_sources('consumer',operations,registry)==['/reference.h5ad',token]
    assert operation_sources('consumer',operations,registry,lineage=True)==[token]
    changed=replace(accepted,run_id='another-run')
    transfer=replace(operations[0],arguments=dict(operations[0].arguments,
        query_h5ad_path=PriorOutputRef(changed,'input_path')))
    assert operation_sources('consumer',(transfer, operations[1]),registry)==[
        '/reference.h5ad','accepted:'+digest(changed.to_dict())]


@pytest.mark.parametrize('language', ['en', 'zh-CN'])
def test_catalog_choice_capture_keeps_scientific_handles_and_original_labels(store, language):
    from agent.locales import message, resolve_locale
    from agent.application.interactive import _present
    from agent.application.interactive_schemas import PresentedResponse
    from agent.application.turns import TurnOutcome
    from agent.application.turn_decisions import Clarify
    from agent.application.responses import summarize
    from types import SimpleNamespace

    origin, _ = pending(store)
    requirement = ScientificRequirement(origin.preparation['task_id'], 'annotation', 'annotate_scATAC_cell_types',
                                        None, 'tissue', 'tissue', 'resource').to_dict()
    requirement.update(applicability={'tissue_context': 'A{label} & B'}, offers=[
                           dict(handle='tissue:UBERON', value='UBERON:1', label='Unknown tissue / No tissue restriction'),
                           dict(handle='tissue:ALL', value='ALL', label='captured source caption')])
    observed = question_record(origin.preparation, origin, [requirement])
    origin = replace(origin, preparation=observed, language=language, language_source='authored')
    state = replace(store.load('session'), interactions=(origin,))
    outcome = summarize(SimpleNamespace(load=lambda _: state), 'session', origin.turn_id,
                        TurnOutcome('clarify', 'clarification', Clarify('missing_parameter_value', ('tissue',))))
    shown = _present(outcome, state, turn_id=origin.turn_id)
    assert outcome.language == resolve_locale(language)
    assert 'A{label} & B' in shown.text and message(language, 'preparation.tissueQuestion') in shown.text
    assert PresentedResponse.from_dict(shown.to_dict()) == shown
    labels = shown.preparation_labels
    assert labels['operand'] == message(language, 'preparation.tissueScope')
    options = owner.choices(origin)
    first, second = [owner.displayed_choice(c, labels) for c in options]
    assert first == options[0] and first['value'] == 'UBERON:1'
    assert second == dict(options[1], display_label=message(language, 'preparation.tissueUnrestricted'))
    assert second['handle'] == 'spp.' + observed['question_version'] + '.' + requirement['requirement_id'] + '.1'
    assert owner.displayed_choice(options[1], {}) == options[1]
    unknown = dict(requirement, member='X_custom_FIELD')
    assert owner.operand_label(unknown, language) == 'X_custom_FIELD'


def test_mapped_control_capture_uses_typed_values_and_preserves_saved_confirmation(store):
    origin, _ = pending(store)
    mapping = [dict(key='group1', label='Group A', choices=[
        dict(value='native_shuffle', label='Original shuffle caption'),
        dict(value='group2', label='Native shuffled control')])]
    req = ScientificRequirement(origin.preparation['task_id'], 'motifs', 'analyze_motif_enrichment', None,
                                'control_bindings', 'control_bindings', 'scalar').to_dict()
    req['applicability'] = {'selection_mapping': mapping}
    origin = replace(origin, preparation=question_record(origin.preparation, origin, [req]))
    captures = owner.capture_labels(origin, req, 'zh-CN')
    option, = owner.choices(origin)
    shown = owner.displayed_choice(option, captures)['selection_mapping'][0]['choices']
    assert [o['value'] for o in shown] == ['native_shuffle', 'group2']
    assert shown[0]['display_label'] == '原生随机打乱对照'
    assert shown[1] == option['selection_mapping'][0]['choices'][1]
    assert owner.displayed_choice(option, {}) == option
    from types import SimpleNamespace
    answer = SimpleNamespace(submission={'clarification_choice': {'handle': option['handle']}}, utterance='',
        preparation={'answers': [dict(provenance='exact_submission', kind='scalar', question_turn_id=origin.turn_id,
                                     requirement_id=req['requirement_id'], value={'group1': 'native_shuffle'})]})
    saved = SimpleNamespace(**{key: getattr(origin, key) for key in ('turn_id', 'admitted', 'prerequisite', 'preparation')},
                            presentation={'preparation_labels': captures})
    assert owner.displayed_answers(answer, [saved], 'en')[0]['text'].endswith('Group A → 原生随机打乱对照')
    assert owner.displayed_answers(answer, [origin], 'zh-CN')[0]['text'].endswith('Group A → Original shuffle caption')


def test_reference_upload_uses_declared_values_and_legacy_instruction_stays_verbatim():
    req = dict(argument='chain_resource_id', kind='resource', messages=['Original upload: A → B'],
               applicability={'reference_upload': dict(kind='liftover_chain', assembly='A', destination_assembly='B')})
    assert owner.question_text(req, 'en') == 'Upload a reusable liftOver chain from A to B for mapped transfer.'
    assert owner.question_text(req, 'zh-CN') == '请上传从 A 到 B 的可复用 liftOver chain 文件，以进行映射迁移。'
    assert owner.legacy_question_text(req, 'zh-CN') == req['messages'][0]


def test_group_selection_is_atomic_typed_and_versioned(store):
    origin, base = pending(store)
    first, second = [replace(base, argument=k, port=k, choices=(1, 2)) for k in ('first', 'second')]
    question = question_record(origin.preparation, origin, (first, second))
    origin = replace(origin, preparation=question)
    tokens = [option['handle'] for option in owner.choices(origin)]
    values = {first.requirement_id: 1, second.requirement_id: 2}

    def answer(handles, supplied=values):
        submission = dict(clarification_choice=dict(question_turn_id=origin.turn_id, handles=handles))
        item = Interaction('reply', '', None, 0, dict(relations={}, bases={}), submission=submission)
        selected = owner.selected_handles(origin, submission['clarification_choice'])
        for r in (first, second):
            owner.validate_choice(r.to_dict(), selected[r.requirement_id], supplied[r.requirement_id])
        return selected

    for invalid in ([tokens[0]], tokens[:2], [tokens[0], tokens[0]], [tokens[0], 'spp.stale']):
        with pytest.raises(SessionConflictError):
            answer(invalid)
    with pytest.raises(SessionConflictError):
        answer(tokens[::2], {first.requirement_id: True, second.requirement_id: 1})
    valid = answer([tokens[3], tokens[0]])
    assert valid[second.requirement_id]['value'] == 2
    assert valid[first.requirement_id]['value'] == 1


def test_category_choices_preserve_observed_types_and_all_levels(tmp_path):
    import anndata
    import numpy as np
    import pandas as pd
    from agent.application.source_observations import ExistingObject, category_choices
    from agent.tools._file_identity import file_sha256

    path = tmp_path / 'data.h5ad'
    obs = pd.DataFrame(dict(code=pd.Categorical([str(i) for i in range(150)] + [None],
                                                categories=[str(i) for i in range(151)]),
                            number=np.arange(151), flag=np.arange(151) % 2 == 0),
                       index=[str(i) for i in range(151)])
    anndata.AnnData(obs=obs).write_h5ad(path)
    source = ExistingObject(str(path), file_sha256(path))
    assert category_choices(source, 'obs', 'code', (str,)) == [str(i) for i in range(150)]
    assert category_choices(source, 'obs', 'number', (int,)) == list(range(151))
    assert category_choices(source, 'obs', 'flag', (int,)) == []
    assert {type(v) for v in category_choices(source, 'obs', 'flag', (bool,))} == {bool}


def test_observation_statistic_collects_independent_dimensions_and_measure(tmp_path):
    import anndata
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from agent.application.source_observations import ExistingObject
    from agent.tools._file_identity import file_sha256
    from agent.orchestration.observation_statistics_registry import prepare_operation, tool_spec
    from agent.orchestration.scientific_inputs import ScientificInputRequired

    path = tmp_path / 'numbers.h5ad'
    frame = pd.DataFrame(dict(arm=['a', 'a', 'b'], site=['a', 'b', 'b'],
                              x=np.arange(3), y=np.arange(3) * 2), index=['a', 'b', 'c'])
    anndata.AnnData(obs=frame).write_h5ad(path)
    obj = ExistingObject(str(path), file_sha256(path))
    context = SimpleNamespace(existing=lambda _: obj, selected={}, registry=None, tool=tool_spec())
    with pytest.raises(ScientificInputRequired) as question:
        prepare_operation(dict(input_path=str(path), statistic='mean'), context)
    assert {r.argument: r.choices for r in question.value.requirements} == {
        'groupby': ('arm', 'site'), 'value_field': ('x', 'y')}
    assert prepare_operation(dict(input_path=str(path), statistic='mean', groupby='site',
                                  value_field='x'), context)['input_sha256'] == obj.sha256


def test_mixed_requirements_share_one_version_and_submission(store):
    origin, base = pending(store)
    def row(key, choices=(), **details):
        return dict(replace(base, port=key, argument=key, choices=choices).to_dict(), applicability=details)

    rows = [row('first', ('A',)), row('second', ('B',)), row('column', ('day', 'wave')),
            row('steps', inline_parameter=True), row('description', inline_parameter=True),
            row('members', multiple_selection=[dict(value='id', label='ID')], select_all=False),
            row('blocks', selection_builder=dict(items=[dict(value='a', label='A')])),
            row('traits', indexed_selection=dict(label='Search'))]
    origin = replace(origin, preparation=question_record(origin.preparation, origin, rows))
    group = owner.grouped_requirements(origin)
    assert [owner.question_mode(r) for r in group] == [
        'confirm', 'confirm', 'select', 'provide', 'provide', 'select', 'select', 'select']
    selected = {c['requirement_id']: c['handle'] for c in owner.choices(origin)}
    assert set(owner.selected_handles(origin, dict(handles=list(selected.values())))) == set(selected)
    assert len(selected) == len(rows)


def test_large_structured_group_is_independent_of_interpreter_proposal_budget():
    from agent.web.app import SubmitTurn
    from agent.application.turn_decisions import _scientific_arguments, _validate_arguments

    rows = [dict(tool='call_scATAC_peaks', step_id=f'peaks{i}', argument='effective_genome_size',
                 value=100, origin='structured') for i in range(40)]
    submitted = SubmitTurn(turn_id='reply', expected_generation=1, parameter_overrides=rows,
        clarification_choice=dict(question_turn_id='question', handles=[f'option{i}' for i in range(len(rows))]))
    values = _scientific_arguments(submitted.parameter_overrides)
    _validate_arguments(values)
    assert len(values) == len(rows)
    with pytest.raises(ValueError, match='Duplicate'):
        _validate_arguments(values + values[:1])


def test_multi_select_preserves_offered_types_order_and_saved_labels(store):
    origin, req = pending(store)
    options = [dict(value=1, label='Number'), dict(value=True, label='Boolean'),
               dict(value='"x"', label='A, "quoted" (1)', confirmation_label='A, "quoted"'),
               dict(value='off', label='Unavailable', disabled=True),
               dict(value='other', label='Absent', available=False)]
    question = dict(req.to_dict(), applicability=dict(multiple_selection=options, select_all=False))
    origin = replace(origin, preparation=question_record(origin.preparation, origin, [question]))
    values = ['"x"', True, 1]
    answer, submitted = reply(origin, req, value=values)
    owner.validate_choice(question, {}, values)
    record = dict(answers=[dict(provenance='exact_submission', kind='scalar',
        question_turn_id=origin.turn_id, requirement_id=req.requirement_id, value=values)])
    saved = replace(answer, preparation=record)
    shown, = owner.displayed_answers(saved, [origin], 'en')
    assert shown['selected_labels'] == ['A, "quoted"', 'Boolean', 'Number']
    assert list(record['answers'][0]['value']) == values
    for rejected in (['off'], ['other'], [True, True], []):
        with pytest.raises(SessionConflictError):
            owner.validate_choice(question, {}, rejected)
