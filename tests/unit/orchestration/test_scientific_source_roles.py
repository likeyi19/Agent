"""Shared historical input roles, including stabilized Resolver dependencies."""

import pytest

from agent.application.scientific_preparation import _bind_candidate_history
from agent.orchestration import build_default_tool_registry
from agent.orchestration.active_context import ActiveContextItem, ActivePlanningContext, planning_context
from agent.orchestration.semantic_compiler import (
    SemanticContextSource, SemanticPlanCandidate, SemanticPlanStep, analyze_candidate,
    candidate_from_record, candidate_record,
)
from agent.schemas import AgentRequest, PriorOutputRef
from agent.schemas.prior_output import PriorOutputBinding
from agent.tools.analysis import cell_representation as rep


@pytest.fixture(scope='module')
def registry():
    return build_default_tool_registry()


def source(name, tool, kind='native_matrix_h5ad.v1'):
    return PriorOutputBinding(name, 'step', tool, 'dataset', kind, '1'*64, '2'*64, '3'*64)


def context(bindings, selected):
    return ActivePlanningContext('session', 'revision', 1, tuple(
        ActiveContextItem(f'ctx.{i}', binding, selected=binding in selected)
        for i, binding in enumerate(bindings)))


def candidate(tool, **ports):
    sources = tuple(SemanticContextSource(port, handle) for port, handle in ports.items())
    return SemanticPlanCandidate((SemanticPlanStep('operation', tool, sources),))


@pytest.mark.parametrize('tool', [rep.PT_PREDICT, rep.OSP_PREDICT])
@pytest.mark.parametrize('selected', [(), (0,), (1,), (0, 1)])
def test_linked_matrix_identity_survives_canonicalization(registry, monkeypatch, tool, selected):
    from agent.orchestration import prior_outputs
    pred, ref = bindings = (source('new', tool), source('measured', 'run_scanpy'))
    previous = source('old', tool)
    exact = [bindings[i] for i in selected]
    offered = context((*bindings, previous), exact)
    request = AgentRequest('plot', 'Project measured and predicted states.',
                           dict(output_dir='/out', include_measured=True))
    calls = []
    monkeypatch.setattr(prior_outputs, 'validate_binding', lambda binding, **kw: calls.append(binding))

    def resolve(tool, port, arguments, *, step_id, required):
        assert required and port.name == 'reference'
        assert arguments['input_path'] == PriorOutputRef(pred, 'analysis_path')
        return dict(reference_path=PriorOutputRef(ref, 'matrix_path'))

    with planning_context(offered):
        first = analyze_candidate(request, candidate(rep.PROJECT, predictions='ctx.0'), registry,
                                  resolve_ports=resolve)
        assert first.disposition.value == 'COMPLETE'
        stable = candidate_from_record(candidate_record(_bind_candidate_history(first, registry, offered)))
    assert calls == [ref]
    with planning_context(context((previous, ref, pred), exact)):
        for _ in range(2):
            final = analyze_candidate(request, stable, registry)
            assert final.disposition.value == 'COMPLETE'
            assert final.operations[0].arguments == first.operations[0].arguments
            assert final.operations[0].arguments['reference_path'].binding == ref
        if pred in exact:
            wrong = candidate(rep.PROJECT, predictions='ctx.0', reference='ctx.1')
            assert analyze_candidate(request, wrong, registry).error.code == 'EXPLICIT_INPUT_CONFLICT'
        swapped = candidate(rep.PROJECT, predictions='ctx.1', reference='ctx.2')
        assert analyze_candidate(request, swapped, registry).error.code == 'EXPLICIT_INPUT_CONFLICT'


@pytest.mark.parametrize('tool', ['compare_cross_species_cells', 'transfer_cross_species_cell_labels'])
def test_independent_embedding_roles(registry, tool):
    anchor, partner = [source(name, rep.EMBED, 'cell_embedding_h5ad.v1') for name in ('first', 'second')]
    request = AgentRequest('transfer', 'Use the two joint-model embeddings.', {'output_dir':'/out'})
    with planning_context(context((anchor, partner), [partner])):
        analysis = analyze_candidate(request, candidate(tool, anchor='ctx.0', partner='ctx.1'), registry)
    assert analysis.disposition.value == 'COMPLETE'
    assert analysis.operations[0].arguments['anchor_path'].binding == anchor
    assert analysis.operations[0].arguments['partner_path'].binding == partner


def test_classification_may_read_both_label_fields_from_one_publication(registry):
    data = source('annotated', rep.PREDICT)
    request = AgentRequest('compare', 'Compare two labeling fields.',
                           dict(output_dir='/out', evaluation='classification'))
    with planning_context(context((data,), [data])):
        analysis = analyze_candidate(request, candidate('evaluate_cell_predictions',
                                     predictions='ctx.0', reference='ctx.0'), registry)
    assert analysis.disposition.value == 'COMPLETE'
    args = analysis.operations[0].arguments
    assert args['input_path'] == args['reference_path'] == PriorOutputRef(data, 'analysis_path')


def test_resolved_historical_source_must_be_selected_and_intact(registry, monkeypatch):
    from agent.orchestration import prior_outputs
    selected, alternate = (source(name, rep.OSP_PREDICT) for name in ('selected', 'other'))
    request = AgentRequest('plot', 'Plot the selected predictions.', dict(output_dir='/out'))
    plan = candidate(rep.PROJECT)
    calls = []

    def check(binding, *, registry):
        calls.append(binding)
        if binding == selected:
            raise ValueError('changed artifact')

    monkeypatch.setattr(prior_outputs, 'validate_binding', check)
    with planning_context(context((selected, alternate), [selected])):
        for value, code in ((alternate, 'EXPLICIT_INPUT_CONFLICT'), (selected, 'PRIOR_OUTPUT_INVALID')):
            def resolve(tool, port, arguments, *, step_id, required):
                return dict(input_path=PriorOutputRef(value, 'analysis_path')) if required else {}

            result = analyze_candidate(request, plan, registry, resolve_ports=resolve)
            assert result.disposition.value == 'INVALID' and result.error.code == code
    assert calls == [alternate, selected]


def test_retained_groups_share_only_their_verified_locator(registry, monkeypatch):
    from dataclasses import asdict, replace
    from types import SimpleNamespace
    from agent.application import scientific_context, turn_context
    from agent.application.session_state import Interaction, OutputLocator, SessionError
    from agent.application.sessions import AnalysisSessions

    binding = source('initial', rep.PT_PREDICT)
    output = OutputLocator('prediction', 'initial', 'step', 'analysis_path', binding.accepted_step_sha256)
    revisions = [SimpleNamespace(revision_id=name, run_id=name, outputs=(output,))
                 for name in ('initial', 'retained')]
    shown = [dict(handle=f'r{i}', revision_id=r.revision_id, output_name=output.name,
                  accepted_step_sha256=output.accepted_step_sha256, tool=rep.PT_PREDICT)
             for i, r in enumerate(revisions)]
    descriptions = [dict(handle=f'g{i}', derived_from=[]) for i in range(2)]
    snapshot = dict(bases=dict(retained=dict(revision_id='retained', outputs=[asdict(output)])),
                    relations=dict(current='retained'), dialogue=dict(outputs=shown, results=descriptions))
    item = Interaction('request', 'Use the retained prediction.', 'retained', 2, snapshot)
    state = SimpleNamespace(session_id='s', interactions=(item,), revisions=revisions, scientific_focus={})
    sessions = AnalysisSessions.__new__(AnalysisSessions)
    sessions._application = SimpleNamespace(registry=registry)
    sessions.load = lambda _: state
    monkeypatch.setattr(scientific_context, 'accepted_objects', lambda *_, selected: {output:(binding, (binding,))})

    def describe(*args, legacy_lineage):
        legacy_lineage.update({row['handle']: [] for row in descriptions})
        return descriptions

    monkeypatch.setattr(turn_context, 'result_descriptions', describe)
    active, _ = sessions.execution_context_for_interaction('s', 'request', admitted=dict(
        operation='plan', context='current', input_results=['g0','g1']))
    assert [i.binding for i in active.items if i.selected] == [binding]
    assert [tuple(r['reusable_inputs']) for r in active.results] == [('ctx.0',), ('ctx.0',)]
    with pytest.raises(SessionError, match='differ'):
        sessions.planning_context_for_interaction('s', 'request', selected_outputs=(
            output, replace(output, accepted_step_sha256='9'*64)))


@pytest.mark.parametrize('prediction,evaluation', [
    (rep.PT_PREDICT, None), (rep.OSP_PREDICT, None),
    (rep.PT_PREDICT, 'perturbation_response'), (rep.OSP_PREDICT, 'perturbation_response'),
    (rep.IMPUTE, 'imputation'),
])
@pytest.mark.parametrize('reference', [None, 'ctx.0', 'ctx.2'])
def test_displaced_proposal_is_resolved_before_freezing(registry, monkeypatch, prediction, evaluation, reference):
    from types import SimpleNamespace as NS
    from agent.application import scientific_context, result_reading, source_observations
    from agent.orchestration import prior_outputs

    recent, early = source('recent', prediction), source('early', prediction)
    measured = source('measured', 'run_scanpy')
    offered = context((recent, early, measured), [recent])
    tool = 'evaluate_cell_predictions' if evaluation else rep.PROJECT
    settings = dict(evaluation=evaluation) if evaluation else dict(include_measured=True)
    request = AgentRequest('test', 'Use the selected published prediction.', dict(output_dir='/out', **settings))
    refs = {} if not reference else dict(reference=reference)
    proposed = candidate(tool, predictions='ctx.1', **refs)
    sessions = NS(_application=NS(registry=registry, run_store=object()))
    view = scientific_context.ScientificContext(sessions, NS(submission={}), offered.items,
                                                dict(context='current'), (), {}, {})
    monkeypatch.setattr(scientific_context, 'role_for', lambda *_:'dataset')
    monkeypatch.setattr(result_reading, 'accepted_parent_source',
                        lambda store, reg, ref:dict(path='original', sha256='a'*64) if ref.binding==recent else None)
    monkeypatch.setattr(source_observations, 'existing_object',
                        lambda ref,*a,**kw:NS(path='original', sha256='a'*64) if ref.binding==measured else None)
    checked = []
    monkeypatch.setattr(prior_outputs, 'validate_binding', lambda binding,**kw:checked.append(binding))

    def resolve(tool, port, arguments, *, step_id, required):
        return view.bind(tool, port, arguments, needs=True)[0] if required else {}

    with planning_context(offered):
        analysis = analyze_candidate(request, proposed, registry, resolve_ports=resolve)
        assert analysis.disposition.value == 'COMPLETE'
        args = analysis.operations[0].arguments
        assert args['input_path'] == PriorOutputRef(recent, 'analysis_path')
        assert args['reference_path'] == PriorOutputRef(measured, 'matrix_path')
        assert recent in checked
        frozen = _bind_candidate_history(analysis, registry, offered)
    with planning_context(context((early, measured, recent), [recent])):
        final = analyze_candidate(request, candidate_from_record(candidate_record(frozen)), registry)
        assert final.operations[0].arguments == args


def test_another_step_cannot_authorize_prediction_substitution(registry):
    recent = source('recent', rep.PT_PREDICT)
    early = source('early', rep.PT_PREDICT)
    measured = source('measured', 'run_scanpy')
    other = SemanticPlanStep('other', 'run_scanpy', (SemanticContextSource('dataset','ctx.0'),))
    request = AgentRequest('test', 'Use the selected prediction.', dict(output_dir='/out', include_measured=True))
    with planning_context(context((recent,early,measured), [recent])):
        for reference in ('ctx.0', 'ctx.2'):
            wrong, = candidate(rep.PROJECT, predictions='ctx.1', reference=reference).steps
            analysis = analyze_candidate(request, SemanticPlanCandidate((other, wrong)), registry)
            assert analysis.disposition.value == 'INVALID'
            assert analysis.error.code == 'EXPLICIT_INPUT_CONFLICT'
            assert analysis.error.diagnostic_fields['target_port'] == 'predictions'


def test_ambiguous_proposal_keeps_only_independent_operands(registry, monkeypatch):
    from types import SimpleNamespace as NS
    from agent.application import scientific_context
    from agent.orchestration import prior_outputs
    early, recent = source('early', rep.PT_PREDICT), source('recent', rep.PT_PREDICT)
    measured = source('measured', 'run_scanpy')
    bindings = (early, recent, measured)
    active = context(bindings, bindings)
    request = AgentRequest('test', 'Project measured outcomes.', dict(output_dir='/out', include_measured=True))
    proposal = candidate(rep.PROJECT, predictions='ctx.0', reference='ctx.2')
    sessions = NS(_application=NS(registry=registry, run_store=object()))
    view = scientific_context.ScientificContext(sessions, NS(submission={}), active.items,
                                                dict(context='current'), (), {}, {})
    monkeypatch.setattr(scientific_context, 'role_for', lambda *_:'dataset')
    monkeypatch.setattr(prior_outputs, 'validate_binding', lambda *a, **kw:None)
    offers = []
    answer = None

    def resolve(tool, port, arguments, *, step_id, required):
        assert required and port.name == 'predictions'
        values, choices = view.bind(tool, port, arguments, answer, needs=True)
        offers.extend(choices)
        return values

    with planning_context(active):
        first = analyze_candidate(request, proposal, registry, resolve_ports=resolve)
        assert first.disposition.value == 'NEEDS_INPUT'
        assert {c['accepted_binding']['run_id'] for c in offers} == {'early','recent'}
        frozen = _bind_candidate_history(first, registry, active)
        assert frozen.steps[0].sources == (SemanticContextSource('reference', binding=measured),)
        answer = next(c for c in offers if c['accepted_binding']==recent.to_dict())
        for attempted in (frozen, proposal):
            restored = analyze_candidate(request, attempted, registry, resolve_ports=resolve)
            assert restored.disposition.value == 'COMPLETE'
            args = restored.operations[0].arguments
            assert args['input_path'].binding == recent
            assert args['reference_path'].binding == measured


def test_optional_classification_reference_does_not_displace_predictions(registry):
    prediction, reference = source('predicted', rep.PREDICT), source('labels', 'run_scanpy')
    request = AgentRequest('test', 'Compare the labels.', dict(output_dir='/out', evaluation='classification'))
    with planning_context(context((prediction, reference), [reference])):
        result = analyze_candidate(request, candidate('evaluate_cell_predictions',
                                   predictions='ctx.0', reference='ctx.1'), registry)
        assert result.disposition.value == 'COMPLETE'
        args = result.operations[0].arguments
        assert args['input_path'].binding == prediction
        assert args['reference_path'].binding == reference


def test_neutral_attachment_is_an_offer_without_measured_lineage(registry, tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    import h5py
    from agent.application import result_reading, scientific_context
    path = tmp_path / 'neutral.h5ad'
    with h5py.File(path, 'w') as handle:
        handle.create_group('obs')
        handle.create_group('var')
    member = dict(resource_id='neutral', record_sha256='0'*64, source_sha256='1'*64,
                  source_path=str(path), input_type='attachment', label='neutral')
    sessions = NS(_application=NS(registry=registry, run_store=object()))
    view = scientific_context.ScientificContext(sessions, NS(submission=dict(attachments=[member])),
                                               (), dict(context='current'), (member,), {}, {})
    tool = registry.get(rep.PROJECT)
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == 'reference')
    prediction = PriorOutputRef(source('selected', rep.PT_PREDICT), 'analysis_path')
    monkeypatch.setattr(result_reading, 'accepted_parent_source', lambda *args: None)
    arguments = dict(input_path=prediction, include_measured=True)
    choice, = view.choices(tool, port, arguments, needs=True)
    assert choice[3] == 0
    values, offers = view.bind(tool, port, arguments, needs=True)
    assert not values and len(offers) == 1
    assert offers[0]['component']['member'] == member


@pytest.mark.parametrize('producer', [rep.PT_PREDICT, rep.OSP_PREDICT])
@pytest.mark.parametrize('include,reference', [(None, True), (True, True), (None, False), (False, False)])
def test_projection_preserves_supplied_operands_and_omission(registry, producer, include, reference):
    pred, ref = source('prediction', producer), source('independent', 'run_scanpy')
    inputs = dict(output_dir='/out')
    if include is not None:
        inputs['include_measured'] = include
    request = AgentRequest('plot', 'Plot these states.', inputs)
    ports = dict(predictions='ctx.0')
    expected = dict(inputs, input_path=PriorOutputRef(pred, 'analysis_path'))
    if reference:
        ports['reference'] = 'ctx.1'
        expected['reference_path'] = PriorOutputRef(ref, 'matrix_path')

    def resolve(tool, port, arguments, *, step_id, required):
        assert not reference and not required and port.name == 'reference'
        return {}

    before = context((pred, ref), [pred])
    with planning_context(before):
        initial = analyze_candidate(request, candidate(rep.PROJECT, **ports), registry, resolve_ports=resolve)
        assert initial.disposition.value == 'COMPLETE'
        assert initial.operations[0].arguments == expected
        stable = _bind_candidate_history(initial, registry, before)
    with planning_context(context((ref, pred), [pred])):
        for _ in range(2):
            stable = candidate_from_record(candidate_record(stable))
            restored = analyze_candidate(request, stable, registry, resolve_ports=resolve)
            assert restored.disposition.value == 'COMPLETE'
            assert restored.operations[0].arguments == expected


@pytest.mark.parametrize('producer,mode', [(rep.PT_PREDICT, 'perturbation_response'),
                                           (rep.OSP_PREDICT, 'perturbation_response'),
                                           (rep.IMPUTE, 'imputation')])
def test_compatible_independent_evaluation_reference_survives(registry, producer, mode):
    pred, ref = source('prediction', producer), source('independent', 'run_scanpy')
    request = AgentRequest('evaluate', 'Evaluate against the independent reference.',
                           dict(output_dir='/out', evaluation=mode))

    def resolve(tool, port, arguments, *, step_id, required):
        assert port.name not in ('predictions', 'reference')
        return {}

    with planning_context(context((pred, ref), [pred])):
        plan = candidate('evaluate_cell_predictions', predictions='ctx.0', reference='ctx.1')
        result = analyze_candidate(request, plan, registry, resolve_ports=resolve)
    assert result.disposition.value == 'COMPLETE'
    assert result.operations[0].arguments['reference_path'] == PriorOutputRef(ref, 'matrix_path')


@pytest.mark.parametrize('producer', [rep.PT_PREDICT, rep.OSP_PREDICT])
def test_invalid_proposed_reference_still_needs_a_replacement(registry, monkeypatch, producer):
    from agent.orchestration import prior_outputs
    pred, other = source('prediction', producer), source('other', producer)
    ref = source('measured', 'run_scanpy')
    request = AgentRequest('plot', 'Show observed outcomes too.', dict(output_dir='/out'))
    checked = []
    monkeypatch.setattr(prior_outputs, 'validate_binding', lambda binding, **kw: checked.append(binding))

    def resolve(tool, port, arguments, *, step_id, required):
        assert required and port.name == 'reference' and 'reference_path' not in arguments
        assert arguments['input_path'].binding == pred
        return dict(reference_path=PriorOutputRef(ref, 'matrix_path'))

    with planning_context(context((pred, other, ref), [pred])):
        plan = candidate(rep.PROJECT, predictions='ctx.0', reference='ctx.1')
        result = analyze_candidate(request, plan, registry, resolve_ports=resolve)
    assert result.disposition.value == 'COMPLETE' and checked == [ref]
    assert result.operations[0].arguments['reference_path'].binding == ref
    assert 'include_measured' not in result.operations[0].arguments


def test_historical_channels_match_registered_member_mappings_without_rebuilding(registry, monkeypatch):
    from dataclasses import replace
    from agent.orchestration import prior_outputs, semantic_compiler
    from agent.schemas.verification_authority import AuthorityError

    for name in registry.planning_names:
        for operand in registry.get(name).input_ports.values():
            for producer in registry.planning_names:
                for port in registry.get(producer).semantic_planning.producer_ports:
                    if not operand.accepts_output(port):
                        continue
                    binding = replace(source('published', producer, port.semantic_type), source_port=port.name)
                    inputs = registry.get(producer).input_ports
                    if operand.required_lineage and inputs[port.lineage_from_port].required_lineage != operand.required_lineage:
                        with pytest.raises(AuthorityError):
                            prior_outputs.channel_for(binding, name, operand.name, registry)
                        continue
                    assert prior_outputs.channel_for(binding, name, operand.name, registry) == semantic_compiler.OutputBinding.resolve(port, operand)
    forged = source('pred', rep.PT_PREDICT, 'cell_embedding_h5ad.v1')
    with pytest.raises(AuthorityError):
        prior_outputs.channel_for(forged, rep.PROJECT, 'predictions', registry)


@pytest.mark.parametrize('tool,inputs', [
    (rep.PROJECT, {'predictions': 'input_path'}),
    (rep.cross.COMPARE, {'anchor':'anchor_path', 'partner':'partner_path'}),
    (rep.cross.TRANSFER, {'anchor':'anchor_path', 'partner':'partner_path'}),
])
def test_fixed_h5ads_need_no_prior_run(registry, tool, inputs):
    from agent.orchestration.semantic_compiler import SemanticRequestInputSource
    args = {key: '/data/'+key+'.h5ad' for key in inputs.values()}
    request = AgentRequest('fixed', 'Use the selected results.', dict(args, output_dir='/out'))
    sources = tuple(SemanticRequestInputSource(role, key) for role, key in inputs.items())
    supplied = SemanticPlanCandidate((SemanticPlanStep('operation', tool, sources),))
    plan = analyze_candidate(request, supplied, registry)
    assert plan.disposition.value == 'COMPLETE'
    assert plan.operations[0].arguments == dict(args, output_dir='/out')


def test_late_selected_object_is_resolved_without_sending_unrelated_history(registry):
    from dataclasses import replace
    import json
    from agent.orchestration.semantic_prompt import build_semantic_planning_prompt
    items = [source(f'run-{i}', 'run_scanpy') for i in range(257)]
    groups = tuple(dict(handle=f'g{i}', relations=[], derived_from=[], reusable_inputs=[f'ctx.{i}'])
                   for i in range(len(items)))
    active = replace(context(items, [items[-1]]), results=groups, task={
        'tool':'inspect_scATAC', 'input_results':['g256']})
    with planning_context(active):
        prompt = json.loads(build_semantic_planning_prompt(AgentRequest('test','Inspect that result.',{}),registry))
        assert active.binding('ctx.256') == items[-1]
        assert [r['handle'] for r in prompt['research_context']['results']] == ['g256']
        assert [r['handle'] for r in prompt['active_outputs']] == ['ctx.256']
        assert active.binding('ctx.129') == items[129]
