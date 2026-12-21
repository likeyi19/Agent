"""Independent downstream operations using the production registry and small saved representations."""
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from agent.orchestration import (
    AgentPlan, AgentRequest, AgentRuntime, FileRunStore, PlanStep, RunStatus, SemanticPlanCandidate,
    SemanticPlanStep, SemanticStepOutputSource, StepOutputRef, build_default_tool_registry,
    build_semantic_compiler_contract, compile_semantic_plan,
)
from agent.orchestration.semantic_compiler import SemanticRegisteredChoiceSource as Choice
from agent.orchestration.scientific_inputs import ScientificInputRequired
from agent.tools.analysis import cell_representation as owner, integration_evaluation as ev, prediction_evaluation
from agent.tools._file_identity import file_sha256


def reference(tmp_path):
    path = tmp_path/'integrated.h5ad'
    data = ad.AnnData(obs=pd.DataFrame({'sample':['A', 'B'] * 60, 'cell_type':['T'] * 60 + ['B'] * 60},
                                       index=[f'r{i}' for i in range(120)]),
                      obsm={ev.KEYS['integrated']: np.random.default_rng(9).normal(size=(120, 512))},
                      uns={'epiagent_rdi':dict(seed=0, batch_label='sample')})
    data.write_h5ad(path)
    return str(path)


def test_only_selected_batch_metric(tmp_path, monkeypatch):
    scib = pytest.importorskip('scib')
    path = reference(tmp_path)
    calls = []
    def score(view, **kwargs):
        calls.append(kwargs)
        assert set(view.obsm) == {'X_epiagent_rdi'} and not view.obsp
        assert ('annotation' in view.obs) == ('label_key' in kwargs)
        return 0.75

    monkeypatch.setattr(scib.metrics, 'kBET', score)
    monkeypatch.setattr(scib.metrics, 'ilisi_graph', score)
    monkeypatch.setattr(ev, '_reference_leiden', lambda *args: pytest.fail('unexpected clustering'))
    monkeypatch.setattr(ev, '_pca', lambda *args: pytest.fail('unexpected PCA'))
    for metric in ('iLISI', 'kBET'):
        args = dict(input_path=path, output_dir=str(tmp_path/metric), metrics=metric)
        context = SimpleNamespace(tool=build_default_tool_registry().get(ev.TOOL))
        if metric == 'kBET':
            with pytest.raises(ScientificInputRequired) as missing:
                ev.prepare_operation(args, context)
            assert [r.argument for r in missing.value.requirements] == ['label_key']
            args.update(label_key='cell_type')
        assert ev.prepare_operation(args, context) == args
        report = ev._execute(args, 'test')
        assert json.loads(Path(report['metrics_path']).read_text())['representations'] == {
            'X_epiagent_rdi': {metric: .75}}
        assert len(calls) == 1
        kwargs = calls.pop()
        assert kwargs['type_'] == 'embed'
        if metric == 'kBET':
            assert kwargs['scaled'] and kwargs['embed'] == 'X_epiagent_rdi'
        else:
            assert kwargs['k0'] == 90 and kwargs['scale'] and kwargs['subsample'] is None


def test_missing_scib_dependency_keeps_other_scores(tmp_path, monkeypatch):
    scib = pytest.importorskip('scib')
    def missing(*args, **kwargs):
        raise ImportError('private dependency path')
    monkeypatch.setattr(scib.metrics, 'kBET', missing)
    result = ev._execute(dict(input_path=reference(tmp_path), output_dir=str(tmp_path/'scores'),
                              metrics='ARI,kBET', label_key='cell_type'), 'test')
    scores = json.loads(Path(result['metrics_path']).read_text())['representations']['X_epiagent_rdi']
    assert isinstance(scores['ari'], float)
    assert 'Unavailable' in scores['kBET'] and 'private' not in scores['kBET']


def test_historical_evaluation_is_read_only(tmp_path):
    from agent.orchestration.historical_evaluation import recorded_registry
    from agent.schemas.verification_authority import digest
    from agent.tools.analysis.sequence_prediction import write
    registry = build_default_tool_registry()
    step = SimpleNamespace(tool_name=owner.QDM, arguments=dict(query_truth_label='truth'))
    historical = recorded_registry(registry, step).get(owner.QDM)
    assert 'query_truth_label' in historical.optional_arguments
    with pytest.raises(RuntimeError, match='read-only'):
        historical.function(**step.arguments)

    pub = owner.OWNERS[owner.RDI].publication
    names = ['reference.h5ad', 'model.pth', 'classifier.pth', 'matching.tsv', 'training.json',
             'metrics.json', 'rdi-batch.png']
    manifest = dict(profile=digest([pub.kind, 'independent scientific figures v2']), contract=pub.contract,
                    native_completion='succeeded', arguments=dict(output_dir=str(tmp_path)), output_files=names,
                    files=[dict(path=str(tmp_path/name)) for name in names])
    path = tmp_path/'manifest.json'
    assert pub.load(path, write(path, manifest))[0] == manifest


def test_registry_composes_analysis_and_evaluation():
    registry = build_default_tool_registry()
    contract = build_semantic_compiler_contract(registry)
    inputs = dict(input_path='/tmp/ref.h5ad', output_dir='/tmp/results', method='epiagent', species='human',
                  assembly='hg38', metrics='ARI', label_key='cell_type')
    def compile_steps(steps):
        return compile_semantic_plan(AgentRequest('rdi', 'Requested analyses', inputs),
                                     SemanticPlanCandidate(tuple(steps)), registry, contract)
    rdi = SemanticPlanStep('integrate', owner.RDI)
    assert len(compile_steps([rdi]).steps) == 1
    compare = SemanticPlanStep('compare', ev.TOOL, (SemanticStepOutputSource('dataset', 'integrate', 'dataset'),))
    plan = compile_steps([rdi, compare])
    assert plan.steps[1].arguments['input_path'] == StepOutputRef('integrate', 'analysis_path')
    assert plan.steps[1].arguments['metrics'] == 'ARI'
    assert 'query_truth_label' not in registry.get(owner.QDM).optional_arguments
    inputs.update(query_path='/tmp/query.h5ad')
    from agent.orchestration import SemanticRequestInputSource as Input
    query = SemanticPlanStep('query', owner.QDM, (Input('dataset', 'query_path'),
                                                  SemanticStepOutputSource('model', 'integrate')))
    assert len(compile_steps([rdi, query]).steps) == 2
    inputs.update(reference_label='truth')
    evaluations = [SemanticPlanStep(method, prediction_evaluation.TOOL, (
        SemanticStepOutputSource('predictions', 'query'), Choice('evaluation', 'classification'),
        Input('reference_label', 'reference_label'), Choice('prediction_method', method))) for method in ('L2', 'cosine')]
    context = SimpleNamespace(tool=registry.get(prediction_evaluation.TOOL), existing=lambda _: None,
                              planned=lambda _: registry.get(owner.QDM).selected_scientific_contract({}).outputs['dataset'])
    with pytest.raises(ScientificInputRequired) as missing:
        prediction_evaluation.prepare_operation(dict(evaluation='classification',
            input_path=StepOutputRef('query', 'analysis_path')), context)
    assert {r.argument for r in missing.value.requirements} == {'reference_label', 'prediction_label'}
    plan = compile_steps([rdi, query, *evaluations])
    assert 'reference_label' not in plan.steps[1].arguments
    for step in plan.steps[2:]:
        assert step.arguments['reference_label'] == 'truth'
        assert step.arguments['input_path'] == StepOutputRef('query', 'analysis_path')
        assert step.arguments['prediction_method'] == step.step_id


@pytest.mark.parametrize('fail', [True, False])
def test_durable_evaluation_and_delivery(tmp_path, monkeypatch, fail):
    from agent.orchestration.prior_outputs import failed_step_inputs, bind_output
    from agent.report.evidence import build_analysis_evidence
    from agent.report.analysis_report import build_analysis_report

    # In-process native execution in this isolated fixture. No provider or model training.
    monkeypatch.setattr(ev, 'call', lambda operation, args, local: local())
    path = reference(tmp_path)
    initial = file_sha256(path)
    registry = build_default_tool_registry()
    store = FileRunStore(tmp_path/'store')
    steps = [PlanStep('first', ev.TOOL, dict(input_path=path, output_dir=str(tmp_path/'first'),
                                            metrics='ARI', label_key='cell_type'))]
    if fail:
        steps.append(PlanStep('second', ev.TOOL, dict(input_path=StepOutputRef('first', 'analysis_path'),
            output_dir=str(tmp_path/'second'), metrics='NMI', label_key='missing'), ('first',)))
    plan = AgentPlan('comparison', 'request', 'fixture', tuple(steps))
    runtime = AgentRuntime(planner=SimpleNamespace(plan=lambda request, registry: plan), registry=registry, run_store=store)
    run = runtime.run(AgentRequest('request', 'Evaluate the saved integration', {}))
    assert run.steps and run.steps[0].verification.passed, run.errors
    assert file_sha256(path) == initial
    step = run.steps[0]
    publication = step.result
    assert file_sha256(publication['analysis_path']) == publication['analysis_sha256']
    if fail:
        assert run.status is RunStatus.FAILED
        assert failed_step_inputs(store.load(run.run_id), registry) == {('first', 'dataset'): 'analysis_path'}
        assert bind_output(store, registry, run.run_id, 'first', 'dataset').manifest_sha256 == publication['manifest_sha256']
    else:
        assert run.status is RunStatus.SUCCEEDED
        from agent.orchestration.prior_outputs import companion_output_bindings
        binding = bind_output(store, registry, run.run_id, 'first', 'evaluation')
        dataset, = companion_output_bindings(binding, store, registry)
        assert dataset.source_port == 'dataset' and dataset.manifest_sha256 == binding.manifest_sha256
        evidence = build_analysis_evidence(run, tmp_path/'evidence', registry=registry)
        report = build_analysis_report(run, evidence, tmp_path/'report', registry=registry)
        assert 'integration' in Path(report['report_path']).read_text().lower()
        spec = registry.get(ev.TOOL).scientific_delivery
        manifest, _ = spec.publication(step.resolved_arguments, publication, step.verification.artifact_authority)
        assert set(Path(pin['path']).name for pin in manifest['files']) == {'metrics.json', 'comparison.h5ad'}
        with open(publication['metrics_path'], 'rb') as stream:
            saved = spec.prepare(stream, 'metrics.json')
        metrics = json.loads(saved)['representations']['X_epiagent_rdi']
        assert 'ari' in metrics and 'nmi' not in metrics
        from agent.application.statistical_delivery import create_statistical_export
        from agent.orchestration.prior_outputs import accepted_step_digest
        output = tmp_path/'delivered.h5ad'
        original = Path(publication['analysis_path'])
        with original.open('rb') as source, output.open('w+b') as destination:
            create_statistical_export(source, destination, dict(tool_name=ev.TOOL,
                accepted_step_sha256=accepted_step_digest(step)), source_sha256=publication['analysis_sha256'],
                source_size_bytes=original.stat().st_size, manifest_sha256=publication['manifest_sha256'],
                max_bytes=8 * 1024**2)
        delivered = ad.read_h5ad(output)
        assert delivered.obs_names.equals(ad.read_h5ad(path).obs_names)
        assert 'X_epiagent_rdi_leiden' in delivered.obs and 'X_epiagent_rdi' in delivered.obsm
