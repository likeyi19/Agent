"""Shared historical input roles, including stabilized Resolver dependencies."""

import pytest

from agent.orchestration import build_default_tool_registry
from agent.orchestration.active_context import ActiveContextItem, ActivePlanningContext, planning_context
from agent.orchestration.semantic_compiler import (
    SemanticContextSource, SemanticPlanCandidate, SemanticPlanStep, analyze_candidate,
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


def candidate(tool, *, inputs=(), **ports):
    from agent.orchestration.semantic_compiler import SemanticRequestInputSource
    sources = tuple(SemanticContextSource(port, handle) for port, handle in ports.items())
    return SemanticPlanCandidate((SemanticPlanStep('operation', tool, sources + tuple(SemanticRequestInputSource(k,k) for k in inputs)),))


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
    with planning_context(offered):
        first = analyze_candidate(request, candidate(rep.PROJECT, inputs=['include_measured'] if 'include_measured' in request.inputs else [], predictions='ctx.0', reference='ctx.1'), registry)
        assert first.disposition.value == 'COMPLETE'
        actual = first.operations[0].arguments
        assert actual['input_path'] == PriorOutputRef(pred, 'analysis_path')
        assert actual['reference_path'] == PriorOutputRef(ref, 'matrix_path')
    with planning_context(context((previous, ref, pred), exact)):
        final = analyze_candidate(request, candidate(rep.PROJECT, inputs=['include_measured'] if 'include_measured' in request.inputs else [], predictions='ctx.2', reference='ctx.1'), registry)
        assert final.operations[0].arguments == actual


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
        analysis = analyze_candidate(request, candidate('evaluate_cell_predictions', inputs=['evaluation'],
                                     predictions='ctx.0', reference='ctx.0'), registry)
    assert analysis.disposition.value == 'COMPLETE'
    args = analysis.operations[0].arguments
    assert args['input_path'] == args['reference_path'] == PriorOutputRef(data, 'analysis_path')


def test_resolved_historical_source_must_be_selected_and_intact(registry, monkeypatch):
    from agent.orchestration import prior_outputs
    selected, alternate = (source(name, rep.OSP_PREDICT) for name in ('selected', 'other'))
    request = AgentRequest('plot', 'Plot the selected predictions.', dict(output_dir='/out'))
    with planning_context(context((selected, alternate), [selected])):
        invalid = analyze_candidate(request, candidate(rep.PROJECT, inputs=['include_measured'] if 'include_measured' in request.inputs else [], predictions='ctx.9'), registry)
        assert invalid.error.code == 'PRIOR_OUTPUT_INVALID'
        resolved = analyze_candidate(request, candidate(rep.PROJECT, inputs=['include_measured'] if 'include_measured' in request.inputs else [], predictions='ctx.0'), registry)
        assert resolved.operations[0].arguments['input_path'].binding == selected


def test_retained_groups_share_only_their_verified_locator(registry, monkeypatch):
    from dataclasses import asdict, replace
    from types import SimpleNamespace
    from agent.application import scientific_context, turn_context
    from agent.application.session_state import Interaction, OutputLocator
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
    state = SimpleNamespace(session_id='s', interactions=(item,), results=revisions)
    sessions = AnalysisSessions.__new__(AnalysisSessions)
    sessions._application = SimpleNamespace(registry=registry, run_store=None)
    sessions.load = lambda _: state
    from agent.orchestration import prior_outputs
    monkeypatch.setattr(prior_outputs, 'bindings_for_outputs',
                        lambda *_, **kw: [(output, (binding,))])
    monkeypatch.setattr(turn_context, 'result_steps', lambda *_: {})
    monkeypatch.setattr(turn_context, 'result_descriptions', lambda *_, **kw: descriptions)
    active, _ = sessions.execution_context_for_interaction('s', 'request', admitted=dict(
        operation='plan', context='current', input_results=['g0','g1']))
    assert [i.binding for i in active.items if i.selected] == [binding]
    assert [tuple(r['reusable_inputs']) for r in active.results] == [('g1',), ('g1',)]
    shown[-1]['accepted_step_sha256'] = '9'*64
    from agent.application.turn_decisions import IntentError
    with pytest.raises(IntentError):
        turn_context.result_groups(snapshot, state)


@pytest.mark.parametrize('prediction,evaluation', [
    (rep.PT_PREDICT, None), (rep.OSP_PREDICT, None),
    (rep.PT_PREDICT, 'perturbation_response'), (rep.OSP_PREDICT, 'perturbation_response'),
    (rep.IMPUTE, 'imputation'),
])
@pytest.mark.parametrize('reference', [None, 'ctx.0', 'ctx.2'])
def test_operation_keeps_specified_compatible_history(registry, monkeypatch, prediction, evaluation, reference):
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
    proposed = candidate(tool, inputs=list(settings), predictions='ctx.1', **refs)
    with planning_context(offered):
        analysis = analyze_candidate(request, proposed, registry)
        if analysis.operations:
            args = analysis.operations[0].arguments
            assert args['input_path'].binding == early
            if reference is None:
                assert 'reference_path' not in args
            else:
                assert args['reference_path'].binding == offered.binding(reference)
        else:
            assert analysis.error.code == 'EXPLICIT_INPUT_CONFLICT' and reference == 'ctx.0'


def test_another_step_cannot_authorize_prediction_substitution(registry):
    recent = source('recent', rep.PT_PREDICT)
    early = source('early', rep.PT_PREDICT)
    measured = source('measured', 'run_scanpy')
    other = SemanticPlanStep('other', 'run_scanpy', (SemanticContextSource('dataset','ctx.0'),))
    request = AgentRequest('test', 'Use the selected prediction.', dict(output_dir='/out', include_measured=True))
    with planning_context(context((recent,early,measured), [recent])):
        for reference in ('ctx.0', 'ctx.2'):
            wrong, = candidate(rep.PROJECT, inputs=['include_measured'] if 'include_measured' in request.inputs else [], predictions='ctx.1', reference=reference).steps
            analysis = analyze_candidate(request, SemanticPlanCandidate((other, wrong)), registry)
            if reference == 'ctx.0':
                assert analysis.error.code == 'EXPLICIT_INPUT_CONFLICT'
                assert analysis.error.diagnostic_fields['target_port'] == 'reference'
            else:
                assert analysis.operations[-1].arguments['input_path'].binding == early
                assert analysis.operations[-1].arguments['reference_path'].binding == measured


def test_ambiguous_proposal_keeps_only_independent_operands(registry, monkeypatch):
    from types import SimpleNamespace as NS
    from agent.application import scientific_context
    from agent.orchestration import prior_outputs
    early, recent = source('early', rep.PT_PREDICT), source('recent', rep.PT_PREDICT)
    measured = source('measured', 'run_scanpy')
    bindings = (early, recent, measured)
    active = context(bindings, bindings)
    request = AgentRequest('test', 'Project measured outcomes.', dict(output_dir='/out', include_measured=True))
    proposal = candidate(rep.PROJECT, inputs=['include_measured'] if 'include_measured' in request.inputs else [], predictions='ctx.0', reference='ctx.2')
    sessions = NS(_application=NS(registry=registry, run_store=object()))
    view = scientific_context.ScientificContext(sessions, NS(submission={}), active.items,
                                                dict(context='current'), (), {})
    monkeypatch.setattr(prior_outputs, 'validate_binding', lambda *a, **kw:None)
    offers = []
    answer = None

    with planning_context(active):
        first = analyze_candidate(request, proposal, registry)
        assert first.operations[0].arguments['reference_path'].binding == measured


def test_optional_classification_reference_does_not_displace_predictions(registry):
    prediction, reference = source('predicted', rep.PREDICT), source('labels', 'run_scanpy')
    request = AgentRequest('test', 'Compare the labels.', dict(output_dir='/out', evaluation='classification'))
    with planning_context(context((prediction, reference), [reference])):
        result = analyze_candidate(request, candidate('evaluate_cell_predictions', inputs=['evaluation'],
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
                                               (), dict(context='current'), (member,), {})
    tool = registry.get(rep.PROJECT)
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == 'reference')
    prediction = PriorOutputRef(source('selected', rep.PT_PREDICT), 'analysis_path')
    monkeypatch.setattr(result_reading, 'accepted_parent_source', lambda *args: None)
    arguments = dict(input_path=prediction, include_measured=True)
    offers = view.choices(tool, port, arguments)
    assert len(offers) == 1 and offers[0]['source_input']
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

    before = context((pred, ref), [pred])
    with planning_context(before):
        initial = analyze_candidate(request, candidate(rep.PROJECT, inputs=list(set(inputs)-{'output_dir'}), **ports), registry)
        assert initial.disposition.value == 'COMPLETE'
        assert initial.operations[0].arguments == expected
        if reference:
            assert initial.operations[0].arguments['reference_path'].binding == ref


@pytest.mark.parametrize('producer,mode', [(rep.PT_PREDICT, 'perturbation_response'),
                                           (rep.OSP_PREDICT, 'perturbation_response'),
                                           (rep.IMPUTE, 'imputation')])
def test_compatible_independent_evaluation_reference_survives(registry, producer, mode):
    pred, ref = source('prediction', producer), source('independent', 'run_scanpy')
    request = AgentRequest('evaluate', 'Evaluate against the independent reference.',
                           dict(output_dir='/out', evaluation=mode))

    with planning_context(context((pred, ref), [pred])):
        plan = candidate('evaluate_cell_predictions', inputs=['evaluation'], predictions='ctx.0', reference='ctx.1')
        result = analyze_candidate(request, plan, registry)
    assert result.disposition.value == 'COMPLETE'
    assert result.operations[0].arguments['reference_path'] == PriorOutputRef(ref, 'matrix_path')


@pytest.mark.parametrize('producer', [rep.PT_PREDICT, rep.OSP_PREDICT])
def test_invalid_proposed_reference_still_needs_a_replacement(registry, monkeypatch, producer):
    from agent.orchestration import prior_outputs
    pred, other = source('prediction', producer), source('other', producer)
    ref = source('measured', 'run_scanpy')
    request = AgentRequest('plot', 'Show observed outcomes too.', dict(output_dir='/out'))
    with planning_context(context((pred, other, ref), [pred])):
        plan = candidate(rep.PROJECT, inputs=['include_measured'] if 'include_measured' in request.inputs else [], predictions='ctx.0', reference='ctx.1')
        result = analyze_candidate(request, plan, registry)
        assert result.error.code == 'EXPLICIT_INPUT_CONFLICT'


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
