"""Provider text is located once; durable scientific span validation stays strict."""
from tests.argument_examples import literal_values
import json

import pytest

from agent.application.turn_decisions import (
    IntentError, ScopedArgument, admit_scientific_argument, parse_decision,
)
from agent.orchestration import build_default_tool_registry


def wire(literal, evidence, *, argument='qvalue', tool='call_scATAC_peaks', **extra):
    return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
        target=tool, arguments=[dict(tool=tool, argument=argument,
                                    literal=literal, evidence=evidence, **extra)])))


@pytest.mark.parametrize('text,literal,evidence', [
    ('Use TSS 4.5.', '4.5', 'TSS 4.5'),
    ('Use depth 20 and flank evidence 20.', '20', 'flank evidence 20'),
    ('Use TSS -0.5.', '-0.5', 'TSS -0.5'),
    ('Use qvalue 1e-3.', '1e-3', 'qvalue 1e-3'),
    ('Use column “细胞 类型”.', '细胞 类型', 'column “细胞 类型”'),
    ('Use TSS 4; correction: use TSS 5.', '5', 'correction: use TSS 5'),
])
def test_exact_text_location(text, literal, evidence):
    declaration, = parse_decision(wire(literal, evidence), utterance=text).arguments
    assert text[declaration.start:declaration.end] == literal
    assert declaration.start == text.index(evidence) + evidence.index(literal)


@pytest.mark.parametrize('text,literal,evidence,reason', [
    ('depth 20 and flank 20', '20', '20', 'ambiguous_parameter'),
    ('TSS 4; TSS 4', '4', 'TSS 4', 'ambiguous_parameter'),
    ('depth 20 and flank 20', '20', 'depth 20 and flank 20', 'ambiguous_parameter'),
    ('Use TSS 5', '5', 'Use TSS  5', 'ungrounded_operand'),
])
def test_no_first_match_or_text_repair(text, literal, evidence, reason):
    with pytest.raises(IntentError, match=reason):
        parse_decision(wire(literal, evidence), utterance=text)


@pytest.mark.parametrize('text,literal', [('TSS 120', '20'), ('TSS -4', '4'),
    ('TSS 1.5', '5'), ('TSS 1e3', '3'), ('TSS 4/3', '3')])
def test_locating_text_does_not_bypass_token_boundary(text, literal):
    try:
        bound, = parse_decision(wire(literal, text), utterance=text).arguments
    except IntentError as exc:
        assert exc.reason == 'ungrounded_operand'
    else:
        # A unique complete token may replace the model's partial representation;
        # the partial span itself still never becomes scientific authority.
        assert bound.literal != literal
        assert text[bound.start:bound.end] == bound.literal
    start = text.index(literal)
    declaration = ScopedArgument('call_scATAC_peaks', 'qvalue', literal, start, start + len(literal))
    spec = build_default_tool_registry().get('call_scATAC_peaks').optional_arguments['qvalue']
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(declaration, text, spec)


@pytest.mark.parametrize('text,literal', [
    ('Extract a 2114-base window.', '2114'),
    ('Use a 200-base window.', '200'),
    ('Use a 5-fold threshold.', '5'),
])
def test_numeric_quantity_modifiers(text, literal):
    declaration, = parse_decision(wire(literal, text), utterance=text).arguments
    spec = build_default_tool_registry().get('call_scATAC_peaks').optional_arguments['qvalue']
    assert admit_scientific_argument(declaration, text, spec) == float(literal)


@pytest.mark.parametrize('text,literal', [
    ('value 20-30', '20'), ('value 20-30', '30'), ('value 20.5', '20'),
    ('value 20e-3', '20'), ('value 20/30', '20'), ('sample_A20', '20'),
    ('value 20%', '20'), ('value 20-base', '2'), ('value -20-base', '20'),
])
def test_quantity_modifier_does_not_admit_partial_numbers(text, literal):
    try:
        bound, = parse_decision(wire(literal, text), utterance=text).arguments
    except IntentError as exc:
        assert exc.reason == 'ungrounded_operand'
    else:
        # A unique complete token may replace the model's partial representation;
        # the partial span itself still never becomes scientific authority.
        assert bound.literal != literal
        assert text[bound.start:bound.end] == bound.literal
    start = text.index(literal)
    declaration = ScopedArgument('call_scATAC_peaks', 'qvalue', literal, start, start + len(literal))
    spec = build_default_tool_registry().get('call_scATAC_peaks').optional_arguments['qvalue']
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(declaration, text, spec)




@pytest.mark.parametrize('text,literal', [
    ('Use 2 attempts with end 1200.', '2'),
    ('Use -2 and end -1200.', '-2'),
    ('Use 0.2 with 10.2.', '0.2'),
    ('Use 1e-2, not 11e-2.', '1e-2'),
    ('Use 1/2 with 11/2.', '1/2'),
    ('Use 2 attempts and a 2-5 range.', '2'),
])
def test_numeric_quote_locations_use_whole_tokens(text, literal):
    declaration, = parse_decision(wire(literal, literal), utterance=text).arguments
    assert declaration.start == text.index(literal)
    assert text[declaration.start:declaration.end] == literal


@pytest.mark.parametrize('text,literal', [
    ('Use 2 here and 2 there, end 1200.', '2'),
    ('Use -2 here and -2 there.', '-2'),
    ('Use 1.2 here and 1.2 there.', '1.2'),
    ('Use 1/2 here and 1/2 there.', '1/2'),
])
def test_independent_numeric_repetition_stays_ambiguous(text, literal):
    with pytest.raises(IntentError, match='ambiguous_parameter'):
        parse_decision(wire(literal, text), utterance=text)




def test_legacy_misindex_is_normalized_only_at_provider_boundary():
    text = 'Use minimum flank evidence 20.'
    value = dict(tool='call_scATAC_peaks', argument='qvalue',
                 literal='20', start=text.index('20') - 1, end=text.index('20') + 1)
    raw = json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
        target='call_scATAC_peaks', arguments=[value])))
    historical, = parse_decision(raw).arguments
    spec = build_default_tool_registry().get('call_scATAC_peaks').optional_arguments['qvalue']
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(historical, text, spec)
    grounded, = parse_decision(raw, utterance=text).arguments
    assert admit_scientific_argument(grounded, text, spec) == 20
    assert historical.start == grounded.start - 1


def test_normalized_model_choice_and_unicode_exact_string():
    registry = build_default_tool_registry()
    for text, literal, tool, argument, extra, expected in [
        ('Use EpiAgent.', 'EpiAgent', 'infer_reference_embeddings', 'method', {'value': 'epiagent'}, 'epiagent'),
        ('Use column “细胞 类型”.', '细胞 类型', 'evaluate_cell_clustering', 'label_key', {}, '细胞 类型'),
    ]:
        declaration, = parse_decision(wire(literal, text, tool=tool, argument=argument, **extra), utterance=text).arguments
        spec = registry.get(tool)
        spec = spec.required_arguments.get(argument, spec.optional_arguments.get(argument))
        assert admit_scientific_argument(declaration, text, spec) == expected


def test_mixed_wire_or_forged_fields_are_not_repaired():
    for extra in ({'start': 0, 'end': 1}, {'source': 'trusted'}):
        with pytest.raises(IntentError, match='invalid_decision'):
            parse_decision(wire('4', 'Use TSS 4', **extra), utterance='Use TSS 4')


def test_categorical_parameter_correction_uses_same_exact_evidence_boundary():
    raw = json.loads(wire('EpiAgent', 'Use EpiAgent.', tool='infer_reference_embeddings',
                          argument='method', value='epiagent'))
    raw['decision'].pop('target')
    raw['decision'].update(kind='set_arguments', task_id='task', step_id='embed')
    decision = parse_decision(json.dumps(raw), utterance='Use EpiAgent.')
    specification = build_default_tool_registry().get('infer_reference_embeddings').required_arguments['method']
    assert admit_scientific_argument(decision.arguments[0], 'Use EpiAgent.', specification) == 'epiagent'


@pytest.mark.parametrize('tool,name,text,subject,value', [
    ('project_response_umap', 'include_measured', '加入实测结果', '实测结果', True),
    ('project_response_umap', 'include_measured', '不要加入实测结果', '实测结果', False),
    ('compare_cross_species_cells', 'project', '使用 UMAP 展示三组细胞', 'UMAP', True),
    ('posttrain_epizoo_model', 'recompute_df', '重新计算文档频率', '文档频率', True),
    ('predict_regulatory_sequences', 'use_amp', '不要使用自动混合精度', '自动混合精度', False),
    ('predict_cell_types', 'filter_rare', 'filter rare predictions', 'rare predictions', True),
    ('train_regulatory_sequence_model', 'shuffle', 'without shuffling samples', 'shuffling samples', False),
    ('train_regulatory_sequence_model', 'shuffle', 'shuffle samples', 'shuffle samples', True),
    ('infer_reference_embeddings', 'zero_shot', '用预训练模型也计算一版', '用预训练模型也计算一版', True),
    ('infer_reference_embeddings', 'zero_shot', 'skip the pretrained baseline', 'pretrained baseline', False),
])
def test_boolean_directives_bind_and_replay(tool, name, text, subject, value):
    from dataclasses import asdict
    from agent.application.turn_decisions import _scientific_arguments
    registry = build_default_tool_registry()
    raw = wire(text, text, tool=tool, argument=name, value=value, subject=subject,
               intent='enable' if value else 'disable', native_function=None)
    decision = parse_decision(raw, utterance=text)
    restored = _scientific_arguments([asdict(d) for d in decision.arguments])
    assert literal_values(registry, text, {}, restored)[name] is value
    with pytest.raises(IntentError, match='ungrounded_operand'):
        literal_values(registry, 'X' + text, {}, restored)
    # An unaddressed declaration cannot suppress an operation's own argument.
    assert parse_decision(raw, utterance=text,
        authoritative=[dict(tool=tool, argument=name, value=not value)]).arguments == decision.arguments


@pytest.mark.parametrize('change,reason', [
    (dict(subject='sample'), 'ungrounded_operand'),
    (dict(subject='other'), 'ungrounded_operand'),
    (dict(value=False), 'ungrounded_operand'),
    (dict(value=1), 'invalid_decision'),
    (dict(intent='ambiguous'), 'ambiguous_parameter'),
    (dict(intent='conflicting'), 'ambiguous_parameter'),
    (dict(literal='shuffle=false', evidence='shuffle=false', subject='shuffle'), 'ambiguous_parameter'),
    (dict(evidence='missing'), 'ungrounded_operand'),
    (dict(argument='ot_max_iterations', tool='evaluate_cell_predictions'), 'invalid_parameter_value'),
    (dict(argument='invented'), 'invalid_parameter_value'),
    (dict(step_id='invented'), 'invalid_decision'),
])
def test_boolean_proposals_require_typed_scoped_consistent_evidence(change, reason):
    item = dict(tool='train_regulatory_sequence_model', argument='shuffle', literal='shuffle samples',
                evidence='shuffle samples', value=True, intent='enable', subject='samples') | change
    text = 'shuffle samples' if change.get('literal') is None else change['literal']
    with pytest.raises(IntentError, match=reason):
        decision = parse_decision(wire(**item), utterance=text)
        literal_values(build_default_tool_registry(), text, {}, decision.arguments)


def test_boolean_proposal_rejects_foreign_function_at_operation_binding():
    from dataclasses import asdict
    from types import SimpleNamespace
    from agent.application.scientific_task import _apply_settings
    from agent.orchestration.semantic_compiler import SemanticPlanCompileError
    text = 'shuffle samples'
    item = dict(tool='train_regulatory_sequence_model', argument='shuffle', literal=text,
                evidence=text, value=True, intent='enable', subject='samples', native_function='pp.scale')
    decision = parse_decision(wire(**item), utterance=text)
    with pytest.raises(SemanticPlanCompileError, match='function changed'):
        _apply_settings(SimpleNamespace(utterance=text),
            dict(argument_step='train', arguments=[asdict(a) for a in decision.arguments]),
            build_default_tool_registry(), {'train': dict(tool_name=item['tool'], sources=[])})


def test_boolean_literal_and_source_scope_preserve_authority():
    from dataclasses import asdict
    from types import SimpleNamespace
    from agent.application.scientific_task import _apply_settings
    from agent.orchestration.semantic_compiler import SemanticPlanCompileError
    registry = build_default_tool_registry()
    args = dict(tool='train_regulatory_sequence_model', argument='shuffle')
    for word, value in [('TRUE', True), ('false', False), ('关闭', False), ('yes', True)]:
        d = parse_decision(wire(word, word, **args), utterance=word)
        assert literal_values(registry, word, {}, d.arguments)['shuffle'] is value
    text = 'shuffle samples'
    bare = parse_decision(wire(text, text, **args), utterance=text)
    with pytest.raises(IntentError, match='ungrounded_operand'):
        literal_values(registry, text, {}, bare.arguments)
    raw = wire(text, text, **args, value=True, intent='enable', subject='samples',
               source='source.0', port='invented')
    d = parse_decision(raw, utterance=text)
    with pytest.raises(SemanticPlanCompileError, match='input changed'):
        _apply_settings(SimpleNamespace(utterance=text),
            dict(argument_step='train', arguments=[asdict(a) for a in d.arguments]), registry,
            {'train': dict(tool_name=args['tool'], sources=[])})
    with pytest.raises(IntentError, match='ambiguous_parameter'):
        parse_decision(raw, utterance=text + ', ' + text)


@pytest.mark.parametrize('name,phrase,selected,expected', [
    ('metrics', 'ARI', ['nmi'], 'ari'),
    ('metrics', 'kBET, iLISI and ARI', ['kBET', 'iLISI', 'ari'], ['kBET', 'iLISI', 'ari']),
    ('representations', '预训练模型', ['zero_shot'], 'zero_shot'),
    ('representations', 'both embeddings', ['zero_shot', 'integrated'], ['zero_shot', 'integrated']),
    ('representations', 'PCA', ['integrated'], 'pca'),
])
def test_evaluation_selection_replays_exact_scoped_declaration(name, phrase, selected, expected):
    from dataclasses import asdict
    from agent.application.turn_decisions import _scientific_arguments
    from agent.tools.analysis.integration_evaluation import TOOL
    tool = build_default_tool_registry().get(TOOL)
    spec = (tool.required_arguments | tool.optional_arguments)[name]
    raw = wire(phrase, phrase, tool=TOOL, argument=name, value=selected)
    decision = parse_decision(raw, utterance=phrase)
    declaration, = _scientific_arguments([asdict(d) for d in decision.arguments])
    assert admit_scientific_argument(declaration, phrase, spec) == expected


@pytest.mark.parametrize('intent', ['ambiguous', 'conflicting'])
def test_unresolved_pretrained_comparison_is_not_a_boolean(intent):
    from agent.tools.analysis.cell_representation import RDI_INFER
    text = 'maybe include the baseline'
    raw = wire(text, text, tool=RDI_INFER, argument='zero_shot', subject='baseline', intent=intent, value=True)
    with pytest.raises(IntentError, match='ambiguous_parameter'):
        declaration, = parse_decision(raw, utterance=text).arguments
        spec = build_default_tool_registry().get(RDI_INFER).optional_arguments['zero_shot']
        admit_scientific_argument(declaration, text, spec)
