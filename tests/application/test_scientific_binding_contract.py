"""Shared typed declarations; semantics and ranges remain Registry-owned."""
from dataclasses import asdict, replace
import json

import pytest

from agent.application.turn_decisions import (
    Execute, IntentError, ParameterAnswer, ScalarChoiceArgument, ScopedArgument,
    admit_scientific_argument,
    decision_schema, interpret, parse_decision,
)
from agent.orchestration import build_default_tool_registry
from agent.orchestration.registry import (
    ArtifactSemanticKind, PlanningProvenanceRole, PlanningSourceEligibility,
)


STRING_DECLARATIONS = (
    ('evaluate_cell_clustering', 'label_key', PlanningProvenanceRole.GROUND_TRUTH),
    ('transfer_cell_labels', 'reference_label_key', PlanningProvenanceRole.REFERENCE),

)


@pytest.fixture(scope='module')
def registry():
    return build_default_tool_registry()


def declaration(utterance, literal, tool='call_scATAC_peaks', argument='qvalue'):
    start = utterance.index(literal)
    return ScopedArgument(tool, argument, literal, start, start + len(literal))


def wire(value):
    return json.dumps(dict(turn_schema_version=1, decision=value))


def public(*, pending=False):
    value = dict(bases={}, relations=[], dialogue=dict(outputs=[],
        tools=['cluster_cells', 'select_scATAC_cells', 'compute_cell_umap'],
        scientific_parameters=[
            dict(tool='cluster_cells', argument='resolution', description='Registered clustering resolution.', required=False),
            dict(tool='select_scATAC_cells', argument='min_qc_fragment_records', description='Registered depth threshold.', required=True),
            dict(tool='call_scATAC_peaks', argument='qvalue', description='Registered exact TSS threshold.', required=True),
            dict(tool='compute_cell_umap', argument='min_dist', description='Registered UMAP parameter.', required=False),
        ]))
    if pending:
        value['dialogue']['pending_prerequisite'] = dict(handle='@parameters', field='parameters',
            objective='Select candidate cells from the accepted QC result.',
            missing=['min_qc_fragment_records', 'min_tss_enrichment'])
    return value


def test_initial_request_and_partial_or_complete_answer_share_typed_declarations():
    utterance = 'Use a minimum depth of 1200 and minimum TSS enrichment 4.5.'
    declarations = (declaration(utterance, '1200', argument='min_qc_fragment_records'),
                    declaration(utterance, '4.5'))
    assert parse_decision(wire(dict(kind='execute_plan', target='select_scATAC_cells',
        arguments=[asdict(item) for item in declarations]))) == Execute('select_scATAC_cells', arguments=declarations)
    for arguments in (declarations[:1], declarations):
        assert parse_decision(wire(dict(kind='answer_parameters', pending='@parameters',
            arguments=[asdict(item) for item in arguments]))) == ParameterAnswer('@parameters', arguments)


@pytest.mark.parametrize('utterance,literal', [
    ('Use threshold 14.5.', '4.5'), ('Use threshold -4.5.', '4.5'),
    ('Use threshold 4.5/2.', '4.5'), ('Use threshold 4.50.', '4.5'),
    ('Use threshold 4.5%.', '4.5'), ('Use threshold 4.5e2.', '4.5'),
])
def test_generic_numeric_spans_reject_truncation_and_units(registry, utterance, literal):
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(declaration(utterance, literal), utterance,
            registry.get('call_scATAC_peaks').optional_arguments['qvalue'])


def test_joint_counts_bind_both_offered_dimensions_and_expose_partition_members(registry):
    from agent.application.dialogue_execution import _bind_arguments, scientific_capabilities, scientific_parameters
    from agent.application.preparation_state import field_operand_message
    from agent.application.turn_decisions import _interpretation_public

    tool = 'summarize_cell_observations'
    utterance = 'Count colors by site.'
    dialogue = dict(outputs=[], tools=[tool, 'split_cells'], capabilities=scientific_capabilities(registry),
                    scientific_parameters=scientific_parameters(registry))
    visible = _interpretation_public(dict(dialogue=dialogue), utterance)['dialogue']['capabilities']
    assert all(key in visible[tool]['description'] for key in ('analysis=counts', 'fields', 'groupby', 'missing_parameters'))
    assert 'remainder_I' in visible['split_cells']['parameters']['groups']['description']
    fields = {'fields': ('colors', 'shade'), 'groupby': ('site', 'location')}
    arguments = [dict(tool=tool, argument='analysis', literal='Count', value='counts', evidence=utterance)]
    for arg, (phrase, field) in fields.items():
        assert visible[tool]['parameters'][arg]['observation_source'] == 'dataset'
        arguments.append(dict(tool=tool, argument=arg, literal=phrase, value=field,
                              source='source.0', mode='offered', evidence=utterance))
    decision = parse_decision(wire(dict(kind='execute_plan', target=tool, arguments=arguments)), utterance=utterance)
    requirement = dict(applicability=dict(observation_field=dict(reference=False)))
    assert field_operand_message(dict(requirement, argument='fields')) == 'preparation.sourceField'
    assert field_operand_message(dict(requirement, argument='groupby')) == 'preparation.groupingField'
    offers = {(tool, arg): ('location', 'shade') for arg in fields}
    assert _bind_arguments(registry, utterance, {}, decision.arguments, field_choices=offers) == {
        'analysis': 'counts', 'fields': 'shade', 'groupby': 'location'}


def test_partition_request_binds_adjacent_field_and_method_in_chinese(registry):
    from agent.application.dialogue_execution import _bind_arguments

    utterance = '对这个数据，按照cell_type分层随机抽样，划分成两个子集，细胞数量分别占2/3和1/3。'
    arguments = [
        dict(tool='split_cells', argument='method', literal='分层随机抽样', value='stratified',
             evidence='按照cell_type分层随机抽样'),
        dict(tool='split_cells', argument='field', literal='cell_type', value='cell_type',
             source='source.0', mode='literal', evidence='按照cell_type分层随机抽样'),
        dict(tool='split_cells', argument='proportions', literal='2/3和1/3',
             evidence='细胞数量分别占2/3和1/3'),
    ]
    decision = parse_decision(wire(dict(kind='execute_plan', target='split_cells', arguments=arguments)),
                              utterance=utterance)
    bound = _bind_arguments(registry, utterance, {}, decision.arguments,
                            field_choices={('split_cells', 'field'): ('cell_type', 'raw_cell_type')})
    assert bound == {'field': 'cell_type', 'method': 'stratified', 'proportions': '2/3和1/3'}


def test_partition_output_count_preserves_quoted_words_and_numeric_grounding(registry):
    from agent.application.dialogue_execution import _bind_arguments, scientific_parameters

    tool = 'split_cells'
    dialogue = dict(outputs=[], tools=[tool], scientific_parameters=scientific_parameters(registry))
    forms = decision_schema(dict(dialogue=dialogue))['$defs']['declaration']['anyOf']
    assert any(row['properties']['argument'].get('enum') == ['n_subsets'] and
               row['properties']['value']['pattern'] == '^[0-9]+$' for row in forms)

    def bind(literal, argument='n_subsets', **normalized):
        utterance = f'Split by study into {literal} files.'
        count = dict(tool=tool, argument=argument, native_function=None, literal=literal,
                     evidence=utterance, **normalized)
        decision = parse_decision(wire(dict(kind='execute_plan', target=tool, arguments=[count])),
                                  utterance=utterance)
        captured, = decision.arguments
        assert utterance[captured.start:captured.end] == captured.literal == literal
        return _bind_arguments(registry, utterance, {}, decision.arguments)

    assert bind('twenty-one', value='21') == bind('21') == {'n_subsets': 21}
    with pytest.raises(IntentError):
        bind('two', argument='seed', value='2')
    with pytest.raises(IntentError):
        bind('3', value='2')
    with pytest.raises(IntentError):
        bind('two', value='2.5')


@pytest.mark.parametrize('utterance,literal', [
    ('Use an unstratified split.', 'stratified'),
    ('Use stratification.', 'strat'),
])
def test_normalized_choice_cannot_quote_a_partial_latin_word(registry, utterance, literal):
    candidate = ScalarChoiceArgument('split_cells', 'method', literal, utterance.index(literal),
                                     utterance.index(literal) + len(literal), 'stratified')
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(candidate, utterance, registry.get('split_cells').optional_arguments['method'])


def test_exact_literal_and_utterance_identity_are_checked(registry):
    utterance = 'Use threshold 4.5.'
    candidate = declaration(utterance, '4.5')
    spec = registry.get('call_scATAC_peaks').optional_arguments['qvalue']
    for invalid in (replace(candidate, literal='4.6'), replace(candidate, end=100)):
        with pytest.raises(IntentError, match='ungrounded_operand'):
            admit_scientific_argument(invalid, utterance, spec)


@pytest.mark.parametrize('changes', [
    {'tool': ''}, {'tool': '../cluster_cells'}, {'argument': 'resolution.x'},
    {'literal': ''}, {'literal': '1' * 4097}, {'start': True}, {'end': False},
    {'start': -1}, {'start': 5, 'end': 3}, {'end': 4097}, {'unexpected': 1},
])
def test_scoped_argument_shape_is_closed(changes):
    candidate = asdict(declaration('Use depth 1200.', '1200', argument='min_qc_fragment_records')) | changes
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='execute_plan', target='select_scATAC_cells', arguments=[candidate])))


@pytest.mark.parametrize('kind', ['execute_plan', 'answer_parameters'])
def test_duplicate_argument_identities_cannot_choose_first_or_last(kind):
    argument = asdict(declaration('Use threshold 4.', '4'))
    value = dict(kind=kind, arguments=[argument, argument])
    if kind == 'execute_plan':
        value['target'] = 'select_scATAC_cells'
    else:
        value['pending'] = '@parameters'
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(value))


def test_historical_and_generic_identity_cannot_conflict():
    argument = asdict(declaration('Use resolution 0.7.', '0.7', 'cluster_cells', 'resolution'))
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='execute_plan', target='cluster_cells',
            argument=argument, arguments=[argument])))


def test_generic_declarations_share_one_scientific_argument_bound(registry):
    from agent.application.dialogue_execution import scientific_parameters
    candidates = [item for item in scientific_parameters(registry)
        if (item['tool'], item['argument']) != ('cluster_cells', 'resolution')]
    assert len(candidates) >= 32
    arguments = [dict(tool=item['tool'], argument=item['argument'], literal='1', start=0, end=1)
        for item in candidates[:32]]
    legacy = dict(tool='cluster_cells', argument='resolution', literal='1', start=0, end=1)
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='execute_plan', target='cluster_cells', arguments=[legacy, *arguments])))
    accepted = parse_decision(wire(dict(kind='execute_plan', target='cluster_cells',
        arguments=[legacy, *arguments[:31]])))
    assert len(accepted.arguments) == 32
    assert accepted.arguments[0].tool == 'cluster_cells'


@pytest.mark.parametrize('arguments', [None, True, {}, '4', [], [{}] * 9])
def test_parameter_answer_requires_one_to_eight_typed_bindings(arguments):
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='answer_parameters', pending='@parameters', arguments=arguments)))






def test_semantic_association_and_partial_answer_meaning_belong_to_existing_interpreter():
    utterance = 'Minimum depth should be 1200.'
    candidate = declaration(utterance, '1200', argument='min_qc_fragment_records')

    class Model:
        def complete(self, *, prompt, response_schema):
            captured = json.loads(prompt)
            assert captured['utterance'] == utterance
            assert any('Partial answers are allowed' in item for item in captured['instructions'])
            assert any('original explicit execution request' in item for item in captured['instructions'])
            return wire(dict(kind='answer_parameters', pending='@parameters', arguments=[asdict(candidate)]))

    assert interpret(Model(), utterance, public(pending=True)) == ParameterAnswer('@parameters', (candidate,))


def test_registry_metadata_offers_only_reviewed_free_text_declarations(registry):
    from agent.application.dialogue_execution import scientific_parameters
    from agent.application.turn_decisions import is_exact_string_argument, is_json_object_argument

    offered = {(item['tool'], item['argument']): item for item in scientific_parameters(registry)}
    reviewed = {(tool, name) for tool, name, _ in STRING_DECLARATIONS}
    reviewed.update({('annotate_scATAC_cell_types', 'group_column'), ('score_dna_variants', 'group_column'),
                     ('evaluate_cell_clustering', 'cluster_key'), ('run_cicero_cds', 'reduced_coordinates_key')})
    reviewed.update({('compute_motif_accessibility','group_key'),('run_chromvar','group_key'),('prepare_scatac_regulatory_sequences','group_key')})
    reviewed.update((tool_name, name) for tool_name in registry.names()
        for name, spec in {**registry.get(tool_name).required_arguments,
                           **registry.get(tool_name).optional_arguments}.items()
        if spec.planning is not None and spec.planning.conversational_exact_string)
    eligible = set()
    unreviewed = set()
    for tool_name in registry.names():
        tool = registry.get(tool_name)
        for name, spec in {**tool.required_arguments, **tool.optional_arguments}.items():
            if is_exact_string_argument(spec):
                eligible.add((tool_name, name))
            elif str in spec.accepted_types and is_json_object_argument(spec):
                item = offered[tool_name, name]
                assert item['json_object'] and 'exact_string' not in item
            elif str in spec.accepted_types and not spec.choices and not any(
                    value in spec.accepted_types for value in (int, float)):
                unreviewed.add((tool_name, name))
    assert eligible == reviewed
    assert reviewed <= offered.keys()
    assert unreviewed and not unreviewed.intersection(offered)


@pytest.mark.parametrize('tool,name,role', STRING_DECLARATIONS)
def test_reviewed_strings_keep_direct_source_and_reference_or_ground_truth_roles(registry, tool, name, role):
    from agent.application.dialogue_execution import _parameter_input, scientific_parameters

    spec = registry.get(tool).required_arguments[name]
    assert spec.accepted_types == (str,) and not spec.choices
    assert spec.planning.scientific_parameter
    assert spec.planning.source_eligibility is PlanningSourceEligibility.REQUEST_INPUT_ONLY
    assert spec.planning.provenance_role is role
    assert not spec.planning.accepted_artifact_kinds and not spec.planning.conversational_choice
    assert _parameter_input(registry, tool, name) == (name, spec)
    item, = [value for value in scientific_parameters(registry)
        if (value['tool'], value['argument']) == (tool, name)]
    assert item['required'] is True and 'choices' not in item


@pytest.mark.parametrize('changes', [
    {'accepted_types': (str, int)},
    {'choices': ('cell_type',)},
    {'planning': None},
])
def test_free_text_eligibility_requires_exact_string_type_without_choices(registry, changes):
    from agent.application.turn_decisions import is_exact_string_argument

    spec = registry.get('evaluate_cell_clustering').required_arguments['label_key']
    assert not is_exact_string_argument(replace(spec, **changes))


@pytest.mark.parametrize('changes', [
    {'scientific_parameter': False},
    {'source_eligibility': PlanningSourceEligibility.REQUEST_INPUT_OR_UPSTREAM_RESULT},
    {'accepted_artifact_kinds': (ArtifactSemanticKind.RAW_SCATAC,)},
    {'provenance_role': None},
    {'provenance_role': PlanningProvenanceRole.QUERY},
    {'provenance_role': PlanningProvenanceRole.BRANCH_PRESERVING},
])
def test_arbitrary_scientific_strings_and_query_operands_do_not_gain_declaration_eligibility(registry, changes):
    from agent.application.turn_decisions import is_exact_string_argument

    spec = registry.get('evaluate_cell_clustering').required_arguments['label_key']
    assert not is_exact_string_argument(replace(spec,
        planning=replace(spec.planning, observation_source=None, **changes)))


@pytest.mark.parametrize('tool,name', [
    ('extract_cell_embeddings', 'trained_model_path'),
    ('posttrain_epizoo_model', 'trained_model_sha256'),
    ('evaluate_cell_clustering', 'output_dir'),
    ('adopt_scATAC_cell_by_ccre', 'reference_manifest_sha256'),
    ('adopt_scATAC_cell_by_ccre', 'assembly'),
])
def test_paths_devices_unreviewed_assemblies_and_digests_stay_excluded(registry, tool, name):
    from agent.application.dialogue_execution import _parameter_input, scientific_parameters
    from agent.application.turn_decisions import is_exact_string_argument

    registered = registry.get(tool)
    spec = registered.required_arguments.get(name, registered.optional_arguments.get(name))
    assert str in spec.accepted_types and not is_exact_string_argument(spec)
    assert not any((item['tool'], item['argument']) == (tool, name)
        for item in scientific_parameters(registry))
    with pytest.raises(IntentError, match='unsupported_intent'):
        _parameter_input(registry, tool, name)


@pytest.mark.parametrize('tool,name,_role', STRING_DECLARATIONS)
@pytest.mark.parametrize('literal', ['cell_type', 'Cell Type', '细胞类型_α', 'Cell.Type-α/β', '123',
                                    '7e-1', 'NaN', ' cell_type ', 'Cell_e\u0301'])
def test_exact_string_declarations_preserve_case_unicode_punctuation_and_spaces(registry, tool, name, _role, literal):
    utterance = '🧬 用所声明的列 "' + literal + '" 完成分析。'
    candidate = declaration(utterance, literal, tool, name)
    spec = registry.get(tool).required_arguments[name]
    value = admit_scientific_argument(candidate, utterance, spec)
    assert type(value) is str and value == literal
    assert candidate.start == len('🧬 用所声明的列 "')
    assert utterance[candidate.start:candidate.end] == literal


@pytest.mark.parametrize('left,right', [('"', '"'), ("'", "'"), ('“', '”'), ('‘', '’'), ('`', '`')])
def test_quoted_string_declaration_selects_only_the_exact_column_name(registry, left, right):
    literal = '细胞类型'
    utterance = 'Evaluate using column ' + left + literal + right + '.'
    candidate = declaration(utterance, literal, 'evaluate_cell_clustering', 'label_key')
    assert admit_scientific_argument(candidate, utterance,
        registry.get(candidate.tool).required_arguments[candidate.argument]) == literal


@pytest.mark.parametrize('literal', ['cell.type', 'cell-type', 'cell/type', 'cell+type', 'Cell_e\u0301'])
def test_unquoted_complete_string_tokens_preserve_exact_column_names(registry, literal):
    utterance = 'Evaluate using column ' + literal + '.'
    candidate = declaration(utterance, literal, 'evaluate_cell_clustering', 'label_key')
    assert admit_scientific_argument(candidate, utterance,
        registry.get(candidate.tool).required_arguments[candidate.argument]) == literal


@pytest.mark.parametrize('token,literal', [
    ('cell.type', 'cell'), ('cell.type', 'type'),
    ('cell-type', 'cell'), ('cell-type', 'type'),
    ('cell/type', 'cell'), ('cell/type', 'type'),
    ('cell+type', 'cell'), ('cell+type', 'type'),
    ('Cell_e\u0301', 'Cell_e'),
])
def test_unquoted_string_spans_reject_punctuation_and_combining_mark_truncation(registry, token, literal):
    utterance = 'Evaluate using column ' + token + '.'
    candidate = declaration(utterance, literal, 'evaluate_cell_clustering', 'label_key')
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(candidate, utterance,
            registry.get(candidate.tool).required_arguments[candidate.argument])


@pytest.mark.parametrize('utterance,literal', [
    ('Evaluate using column "cell_type".', 'cell'),
    ('Evaluate using column "cell_type".', 'type'),
    ('Evaluate using column "cell_type".', '"cell_type"'),
    ("Evaluate using column 'cell_type'.", "'cell_type'"),
    ('Evaluate using column “细胞类型”.', '“细胞类型”'),
])
def test_partial_or_quote_inclusive_string_literals_fail_closed(registry, utterance, literal):
    candidate = declaration(utterance, literal, 'evaluate_cell_clustering', 'label_key')
    with pytest.raises(IntentError):
        admit_scientific_argument(candidate, utterance,
            registry.get(candidate.tool).required_arguments[candidate.argument])


@pytest.mark.parametrize('token,literal', [
    ('Cell Type α', 'Type'),
    ('Cell Type α', 'Type α'),
    ('Cell / Type / α', 'Type'),
    ('Cell / Type / α', '/ Type /'),
])
def test_a_middle_word_or_punctuation_span_cannot_replace_the_complete_quoted_column(registry, token, literal):
    utterance = 'Evaluate using column "' + token + '".'
    candidate = declaration(utterance, literal, 'evaluate_cell_clustering', 'label_key')
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(candidate, utterance,
            registry.get(candidate.tool).required_arguments[candidate.argument])


def test_an_unmatched_other_quote_cannot_hide_truncation_of_the_declared_quoted_column(registry):
    utterance = 'For \'an unmatched quote, use column "Cell Type α".'
    candidate = declaration(utterance, 'Type', 'evaluate_cell_clustering', 'label_key')
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(candidate, utterance,
            registry.get(candidate.tool).required_arguments[candidate.argument])


@pytest.mark.parametrize('utterance,literal', [
    ('Evaluate using column "Cell / Type / α".', 'Cell / Type / α'),
    ('Use the patient\'s column "T cell".', 'T cell'),
    ('Use the dataset\'s column "T\'s cell".', "T's cell"),
    ('Use the request "Evaluate using column \'Cell Type\'."', 'Cell Type'),
])
def test_complete_quoted_columns_with_spaces_punctuation_and_contractions_remain_exact(registry, utterance, literal):
    candidate = declaration(utterance, literal, 'evaluate_cell_clustering', 'label_key')
    assert admit_scientific_argument(candidate, utterance,
        registry.get(candidate.tool).required_arguments[candidate.argument]) == literal


@pytest.mark.parametrize('literal', [' ', '\t', '\n'])
def test_blank_string_declarations_are_never_scientific_defaults(registry, literal):
    utterance = 'Evaluate using column "' + literal + '".'
    with pytest.raises(IntentError, match='invalid_parameter_value'):
        admit_scientific_argument(declaration(utterance, literal, 'evaluate_cell_clustering', 'label_key'),
            utterance, registry.get('evaluate_cell_clustering').required_arguments['label_key'])


def test_exact_string_utterance_identity_rejects_fabricated_and_utf8_byte_offsets(registry):
    utterance = '🧬 用列 "细胞类型" 评价聚类。'
    candidate = declaration(utterance, '细胞类型', 'evaluate_cell_clustering', 'label_key')
    spec = registry.get(candidate.tool).required_arguments[candidate.argument]
    byte_start = len(utterance[:candidate.start].encode('utf-8'))
    for invalid in (replace(candidate, literal='细胞类别'), replace(candidate, end=100),
                    replace(candidate, start=byte_start, end=byte_start + len(candidate.literal))):
        with pytest.raises(IntentError, match='ungrounded_operand'):
            admit_scientific_argument(invalid, utterance, spec)


def test_string_initial_and_pending_wires_reuse_scoped_argument_without_choice_normalization(registry):
    from agent.application.dialogue_execution import scientific_parameters

    utterance = 'Evaluate clustering using "Cell Type".'
    candidate = declaration(utterance, 'Cell Type', 'evaluate_cell_clustering', 'label_key')
    for kind in ('execute_plan', 'answer_parameters'):
        value = dict(kind=kind, arguments=[asdict(candidate)])
        if kind == 'execute_plan':
            value['target'] = candidate.tool
        else:
            value['pending'] = '@parameters'
        parsed = parse_decision(wire(value))
        assert parsed.arguments == (candidate,) and type(parsed.arguments[0]) is ScopedArgument



def test_exact_strings_cannot_use_choice_normalization_to_substitute_another_column(registry):
    from agent.application.dialogue_execution import _bind_arguments

    utterance = 'Evaluate using column "Cell Type".'
    candidate = declaration(utterance, 'Cell Type', 'evaluate_cell_clustering', 'label_key')
    parsed = parse_decision(wire(dict(kind='execute_plan', target=candidate.tool,
        arguments=[asdict(candidate) | {'value': 'cell_type'}])))
    with pytest.raises(IntentError, match='invalid_reference'):
        _bind_arguments(registry, utterance, {}, parsed.arguments)






def test_unmatched_same_family_quote_cannot_conceal_a_truncated_column(registry):
    utterance = 'A stray " precedes column "Cell Type α".'
    candidate = declaration(utterance, 'Type', 'evaluate_cell_clustering', 'label_key')
    with pytest.raises(IntentError, match='ungrounded_operand'):
        admit_scientific_argument(candidate, utterance,
            registry.get(candidate.tool).required_arguments[candidate.argument])
