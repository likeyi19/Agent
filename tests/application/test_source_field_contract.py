"""Source-qualified observation declarations share ordinary role admission.

Scripted semantics exercise source identity, field intent and compiler/preflight;
the executor deliberately withholds native scientific production.
"""
import json
from pathlib import Path

import anndata as ad
import pandas as pd
import pytest

from agent.application import InteractiveAgentApplication
from agent.application.dialogue_execution import scientific_parameters
from agent.application.turn_decisions import (
    IntentError, ScalarChoiceArgument, ScopedArgument, SourceFieldArgument,
    admit_scientific_argument, parse_decision,
)
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas.orchestration import _serialize
from test_multi_input_role_admission import LABEL, PROFILE, TransferBindingModel, transfer_binding_harness


PHRASE = 'the supplied reference annotations'
REQUEST = f'Transfer labels to the query using {PHRASE}.'


class Model(TransferBindingModel):
    def __init__(self, calls, *, reference, query, mode='offered', field=LABEL,
                 equal_role=False, conflict=False):
        super().__init__(calls)
        self.reference, self.query, self.mode, self.field = reference, query, mode, field
        self.equal_role, self.conflict = equal_role, conflict

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        if 'turn_schema_version' in value:
            self.calls.append(dict(value=value, prompt=prompt, schema=response_schema))
            self.files = value['dialogue']['current_turn_sources']
            index = int(self.reference.split('.')[1])
            if 'object_details' not in value:
                handle = self.files[index] if index < len(self.files) else 'source.unavailable'
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='inspect_capabilities',
                    requests=[dict(object=handle)])))
            self.roles = [dict(port='reference_dataset', source=self.query if self.conflict else self.reference),
                          dict(port='query_dataset', source=self.query)]
            self.label = self.field
            return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                target='transfer_cell_labels', input_files=self.files)), ensure_ascii=False)
        return super().complete(prompt=prompt, response_schema=response_schema)


def case(tmp_path, *, reverse=False, outside_page=False, **options):
    seed, records, group, executor, calls, companions = transfer_binding_harness(tmp_path)
    if outside_page:
        original = ad.read_h5ad(records[0].source_path)
        labels = list(original.obs[LABEL])
        original.obs = pd.DataFrame({f'field_{index}':pd.Categorical(['one'] * original.n_obs)
            for index in range(65)}, index=original.obs_names)
        original.obs[LABEL] = pd.Categorical(labels)
        path = Path(records[0].source_path).with_name('many-fields.h5ad')
        original.write_h5ad(path)
        records[0] = seed.resources.register('many-fields', path, label='Reference with a bounded field page',
            attribution='Simulated metadata paging fixture only.')
    selected = list(reversed(records)) if reverse else records
    group = seed.resources.compose_group([record.resource_id for record in selected], companions)
    reference, query = ('source.1', 'source.0') if reverse else ('source.0', 'source.1')
    options = dict(reference=reference, query=query) | options
    app = InteractiveAgentApplication(seed._application.workspace_root, model_profiles=(PROFILE,),
        default_profile_id=PROFILE.profile_id, registry=seed._application.registry, executor=executor,
        approved_source_roots=(tmp_path/'approved',),
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _: Model(calls, **options)}))
    return app, records, group, executor, calls


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('equal_role', [False, True])
def test_field_source_assertion_supplies_only_its_registry_dataset_port(tmp_path, reverse, equal_role):
    app, records, group, executor, calls = case(tmp_path, reverse=reverse, equal_role=equal_role)
    result = app.submit_turn('session', 'field', REQUEST, expected_generation=0, registered_input=group)
    assert result.error.code == 'TEST_SCIENCE_WITHHELD', result.to_dict()
    step, = executor.plans[0].steps
    assert step.arguments['reference_h5ad_path'] == records[0].source_path
    assert step.arguments['query_h5ad_path'] == records[1].source_path
    assert step.arguments['reference_label_key'] == LABEL and LABEL not in REQUEST
    interaction, = app._application.sessions.load('session').interactions
    op, = app._application.sessions.load('session').current_task['operations']
    sources = {s['target_port']:s for s in op['sources']}
    assert sources['reference_label_key']['value'] == LABEL
    reference = 'source.' + records[0].resource_id
    assert sources['reference_dataset']['input_name'] == reference
    assert sources['query_dataset']['input_name'] == 'source.' + records[1].resource_id
    # Field offers stay attached to the captured source; the fixed proposal
    # schema is not the catalog or the authority for that association.
    assert not calls[0]['value']['dialogue'].get('source_fields')
    offered = {row['source']: row['fields'] for row in calls[1]['value']['object_details']}
    assert set(offered) == {reference}
    assert LABEL in offered[reference]
    from agent.orchestration.semantic_prompt import capability_details
    details = capability_details(app._application.registry, {'transfer_cell_labels': None})
    assert details['tools']['transfer_cell_labels']['parameters'][
        'reference_label_key']['observation_source'] == 'reference_dataset'



@pytest.mark.parametrize('change', [dict(reference='source.1'), dict(reference='source.9'),
    dict(conflict=True), dict(field='never offered')])
def test_wrong_source_unknown_handle_conflicting_role_and_unoffered_name_fail_closed(tmp_path, change):
    app, _, group, executor, _ = case(tmp_path, **change)
    result = app.submit_turn('session', 'invalid', REQUEST, expected_generation=0, registered_input=group)
    assert not executor.plans
    if change.get('reference') == 'source.9':
        assert result.error.code == 'INTERACTIVE_INTENT_BINDING_INVALID'
    else:
        assert result.status == 'clarification'
        requirement, = app._application.sessions.load('session').interactions[-1].preparation['requirements']
        assert requirement['argument'] == 'reference_label_key'
    state = app._application.sessions.load('session')
    assert not state.turns and not state.revisions


def test_field_beyond_former_offer_window_is_available_and_binds(tmp_path):
    app, records, group, executor, calls = case(tmp_path, outside_page=True, mode='literal')
    text = f'Transfer labels using reference column "{LABEL}".'
    result = app.submit_turn('session', 'exact', text, expected_generation=0, registered_input=group)
    assert result.error.code == 'TEST_SCIENCE_WITHHELD', result.to_dict()
    row, = calls[1]['value']['object_details']
    assert row['complete'] and LABEL in row['fields']
    step, = executor.plans[0].steps
    assert step.arguments['reference_h5ad_path'] == records[0].source_path
    assert step.arguments['reference_label_key'] == LABEL


def test_offered_mode_does_not_fall_back_when_its_value_equals_an_unoffered_literal(tmp_path):
    app, _, group, executor, _ = case(tmp_path, field=PHRASE)
    result = app.submit_turn('session', 'no-fallback', REQUEST, expected_generation=0, registered_input=group)
    assert result.status == 'clarification' and not executor.plans
    assert all(c.get('value') != PHRASE for c in result.clarification_choices)
    assert not app._application.sessions.load('session').turns


def test_source_qualified_wire_requires_value_and_mode_and_retains_old_readers():
    def wire(argument):
        return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
            target='transfer_cell_labels', arguments=[argument])))
    text = 'Use supplied annotations.'
    base = dict(tool='transfer_cell_labels', argument='reference_label_key',
                literal='supplied annotations', evidence='supplied annotations')
    complete = base | dict(source='source.0', value='cell identity', mode='offered')
    decision = parse_decision(wire(complete), utterance=text)
    assert isinstance(decision.arguments[0], SourceFieldArgument)
    for key in ('value', 'mode'):
        with pytest.raises(IntentError):
            parse_decision(wire({name:value for name,value in complete.items() if name != key}), utterance=text)
    assert type(parse_decision(wire(base), utterance=text).arguments[0]) is ScopedArgument
    assert type(parse_decision(wire(base | dict(value='cell identity')), utterance=text).arguments[0]) is ScalarChoiceArgument






@pytest.mark.parametrize('mode', ['offered', 'literal'])
def test_modes_cannot_silently_reinterpret_the_same_natural_reference(tmp_path, mode):
    app, _, _, _, _ = case(tmp_path)
    argument = app._application.registry.get('transfer_cell_labels').required_arguments['reference_label_key']
    start = REQUEST.index(PHRASE)
    selected = SourceFieldArgument('transfer_cell_labels', 'reference_label_key', PHRASE,
        start, start + len(PHRASE), LABEL, 'source.0', mode)
    if mode == 'offered':
        assert admit_scientific_argument(selected, REQUEST, argument, observation_fields=(LABEL,)) == LABEL
    else:
        with pytest.raises(IntentError) as error:
            admit_scientific_argument(selected, REQUEST, argument, observation_fields=(LABEL,))
        assert error.value.diagnostic_reason == 'source_field_literal_mismatch'


def test_source_field_shape_cannot_be_reused_as_a_static_scalar_choice(tmp_path):
    app, _, _, _, _ = case(tmp_path)
    spec = app._application.registry.get('epizoo_embed_cells').required_arguments['species']
    text = 'Use human cells.'
    selected = SourceFieldArgument('epizoo_embed_cells', 'species', 'human', 4, 9,
                                  'human', 'source.0', 'offered')
    with pytest.raises(IntentError):
        admit_scientific_argument(selected, text, spec)
