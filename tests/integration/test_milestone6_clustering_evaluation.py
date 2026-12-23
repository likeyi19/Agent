"""Offline production-path acceptance for Milestone 6.2 evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics import (
    adjusted_mutual_info_score, adjusted_rand_score, homogeneity_score,
    normalized_mutual_info_score,
)

from agent.orchestration import (
    AgentPlan,
    AgentRequest,
    AgentRuntime,
    FileRunStore,
    PlanStep,
    RunStatus,
    StepOutputRef,
    build_default_tool_registry,
    verify_step,
)
from agent.tools import evaluate_cell_clustering



class FixedPlanner:
    def __init__(self, plan: AgentPlan) -> None:
        self.plan_value = plan

    def plan(self, request, registry):
        return self.plan_value


def _artifacts(tmp_path: Path) -> tuple[Path, Path, tuple[str, ...]]:
    ids = tuple(f"cell-{index}" for index in range(8))
    labels = ("a", "a", "b", "b", "c", "c", "d", "d")
    reference_path = tmp_path / "reference.h5ad"
    ad.AnnData(
        X=sparse.csr_matrix((8, 100), dtype=np.float32),
        obs=pd.DataFrame({"celltype": labels}, index=pd.Index(ids)),
    ).write_h5ad(reference_path)

    analysis = ad.AnnData(
        obs=pd.DataFrame({"leiden": labels}, index=pd.Index(ids))
    )
    analysis.uns['agent_native_invocation'] = dict(function='snapatac2.tl.leiden', parameters={'resolution':1.},source_sha256='a'*64)
    analysis_path = tmp_path / "clustered.h5ad"
    analysis.write_h5ad(analysis_path)
    return reference_path, analysis_path, ids


@pytest.mark.parametrize('settings,expected', [({}, 2), ({'plot_umap':False}, 1), ({'plot':False}, 0)])
def test_real_evaluation_through_registry_verifier_and_durable_runtime(
    tmp_path: Path, settings, expected,
) -> None:
    reference_path, analysis_path, ids = _artifacts(tmp_path)
    output_dir = tmp_path / "outputs"
    analysis = ad.read_h5ad(analysis_path)
    analysis.obsm['X_umap'] = np.arange(16).reshape(8, 2)
    analysis.write_h5ad(analysis_path)
    plan = AgentPlan(
        "milestone6-2-real",
        "request-1",
        "integration",
        (
            PlanStep("inspect", "inspect_scATAC", {"path": str(reference_path)}),
            PlanStep(
                "evaluate",
                "evaluate_cell_clustering",
                {
                    "analysis_path": str(analysis_path),
                    "reference_h5ad_path": StepOutputRef("inspect", "input_path"),
                    "label_key": "celltype",
                    "output_dir": str(output_dir), **settings,
                },
                ("inspect",),
            ),
        ),
    )
    store = FileRunStore(tmp_path / "store")
    runtime = AgentRuntime(
        planner=FixedPlanner(plan),
        registry=build_default_tool_registry(),
        run_store=store,
    )
    result = runtime.run(AgentRequest("request-1", "evaluate clustering", {}))
    assert result.status is RunStatus.SUCCEEDED
    evaluation = result.steps[-1]
    assert evaluation.verification is not None and evaluation.verification.passed
    payload = evaluation.result
    assert payload is not None
    assert payload["n_cells"] == len(ids)
    assert all(payload[name] == 1.0 for name in ("nmi", "ari", "ami", "homogeneity"))
    report = json.loads(Path(payload["report_path"]).read_text(encoding="utf-8"))
    assert report["counts"]["n_cells"] == len(ids)
    assert report["validation"] == {"cell_order_preserved": True, "finite": True}
    assert set(report["metrics"]) == {"nmi", "ari", "ami", "homogeneity"}
    json.dumps(result.to_dict(), allow_nan=False)
    from agent.report.evidence import build_analysis_evidence
    from agent.report.visualization import _verified_evidence_snapshot, _publish_visualizations
    registry = build_default_tool_registry()
    evidence = build_analysis_evidence(result, tmp_path/'evidence', registry=registry)
    snapshot = _verified_evidence_snapshot(result, evidence, registry)
    _publish_visualizations(snapshot, tmp_path/'views', True)
    assert len(list((tmp_path/'views').rglob('*.png'))) == expected
    from agent.application.result_reading import evaluation_plots, _coordinate_input
    from agent.orchestration.prior_outputs import accepted_step_digest
    from types import SimpleNamespace
    sessions = SimpleNamespace(_application=SimpleNamespace(run_store=store))
    selected = dict(run_id=result.run_id, step_id='evaluate', output_key='report_path',
                    accepted_step_sha256=accepted_step_digest(evaluation))
    (panel,), files = evaluation_plots(sessions, selected, ['clustering-metrics'])
    assert not files and panel.figure_kind == 'clustering-metrics'
    if payload.get('layout_path'):
        from agent.tools._file_identity import file_sha256
        _, xy, identity, *_ = _coordinate_input(sessions, selected)
        assert identity['source_sha256'] == file_sha256(payload['analysis_path'])
        np.testing.assert_array_equal(xy, analysis.obsm['X_umap'])




def _verification_case(tmp_path: Path):
    reference, analysis, _ = _artifacts(tmp_path)
    output = tmp_path / "output"
    result = evaluate_cell_clustering(analysis, reference, "celltype", output)
    arguments = {
        "analysis_path": str(analysis),
        "reference_h5ad_path": str(reference),
        "label_key": "celltype",
        "output_dir": str(output),
    }
    step = PlanStep("evaluate", "evaluate_cell_clustering", arguments)
    return reference, analysis, result, arguments, step


def test_verifier_independently_accepts_recomputed_metrics(tmp_path: Path) -> None:
    _, _, result, arguments, step = _verification_case(tmp_path)
    verification = verify_step(
        step, arguments, result, build_default_tool_registry()
    )
    assert verification.passed
    assert any(
        check.name == "evaluation_metrics_recomputed" and check.passed
        for check in verification.checks
    )


@pytest.mark.parametrize('shared', [True, False])
@pytest.mark.parametrize('native', [True, False])
def test_explicit_operands_match_sklearn_for_both_source_layouts(tmp_path, shared, native):
    reference, analysis, _ = _artifacts(tmp_path)
    label = 'obs.细胞类型 Δ (reference)!'
    predicted = ['0', '0', '0', '1', '1', '1', '2', '2']
    truth = ad.read_h5ad(reference).obs['celltype']
    clustered = ad.read_h5ad(analysis)
    cluster = 'leiden' if native else 'Partition from another tool'
    clustered.obs[cluster] = predicted
    if not native:
        del clustered.uns['agent_native_invocation']
    if shared:
        clustered.obs[label] = truth
        reference = analysis
    else:
        annotated = ad.read_h5ad(reference)
        annotated.obs[label] = truth
        annotated.write_h5ad(reference)
    clustered.write_h5ad(analysis)
    result = evaluate_cell_clustering(analysis, reference, label, tmp_path / 'metrics', cluster_key=cluster)
    assert result['label_key'] == label
    assert result['analysis_path'] == str(analysis)
    assert result['reference_h5ad_path'] == str(reference)
    assert result['average_method'] == 'arithmetic'
    assert {name: result[name] for name in ('nmi', 'ari', 'ami', 'homogeneity')} == pytest.approx({
        'nmi': normalized_mutual_info_score(truth, predicted, average_method='arithmetic'),
        'ari': adjusted_rand_score(truth, predicted),
        'ami': adjusted_mutual_info_score(truth, predicted, average_method='arithmetic'),
        'homogeneity': homogeneity_score(truth, predicted),
    })
    arguments = dict(analysis_path=str(analysis), reference_h5ad_path=str(reference),
                     label_key=label, cluster_key=cluster, output_dir=str(tmp_path / 'metrics'))
    assert verify_step(PlanStep('agreement', 'evaluate_cell_clustering', arguments), arguments, result,
                       build_default_tool_registry()).passed
    provenance = json.loads(Path(result['report_path']).read_text())['provenance']
    assert provenance['analysis_stage'] == ('clustering' if native else 'unspecified')
    assert (provenance['analysis_provenance_sha256'] is not None) == native


def test_shared_source_requires_distinct_columns_and_complete_labels(tmp_path):
    _, analysis, _ = _artifacts(tmp_path)
    clustered = ad.read_h5ad(analysis)
    clustered.obs['another grouping'] = clustered.obs['leiden'].copy()
    clustered.write_h5ad(analysis)
    with pytest.raises(ValueError, match='distinct observation fields'):
        evaluate_cell_clustering(analysis, analysis, 'leiden', tmp_path / 'same-column')
    with pytest.raises(ValueError, match='lacks cluster key'):
        evaluate_cell_clustering(analysis, analysis, 'leiden', tmp_path / 'wrong-grouping',
                                 cluster_key='missing grouping')
    clustered.obs['reference'] = ['a', 'a', 'b', 'b', 'c', 'c', 'd', None]
    clustered.write_h5ad(analysis)
    with pytest.raises(ValueError, match='missing label values'):
        evaluate_cell_clustering(analysis, analysis, 'reference', tmp_path / 'missing')


def test_same_run_can_choose_a_retained_field_before_its_producer_runs(tmp_path):
    from types import SimpleNamespace
    from agent.application.scientific_preparation import source_field_offers

    registry = build_default_tool_registry()
    reference, _, _ = _artifacts(tmp_path)
    data = ad.read_h5ad(reference)
    field = 'obs. Group Δ!'
    data.obs[field] = data.obs['celltype']
    data.obs['leiden'] = data.obs['celltype']
    data.write_h5ad(reference)
    source = StepOutputRef('cluster', 'matrix_path')
    selected = {'cluster': ('run_scanpy', dict(function_name='tl.leiden', input_path=str(reference)))}
    interaction = SimpleNamespace(submission=None, snapshot={})
    offers = source_field_offers(registry, interaction, (), registry.get('evaluate_cell_clustering'),
                                'label_key', {'reference_h5ad_path': source}, selected)
    assert {option['value'] for option in offers} == {'celltype', field}
    chosen = next(option for option in offers if option['value'] == field)
    assert chosen['label'] == 'obs.' + field
    assert chosen['component']['path'] == str(reference)


@pytest.mark.usefixtures('native_research_subprocess')
def test_native_same_run_publication_supplies_both_evaluation_operands(tmp_path):
    reference, _, _ = _artifacts(tmp_path)
    data = ad.read_h5ad(reference)
    data.obsm['X_spectral'] = np.array([[float(i // 2), (i % 2) / 10] for i in range(data.n_obs)])
    data.write_h5ad(reference)
    grouped = StepOutputRef('cluster', 'matrix_path')
    steps = (
        PlanStep('neighbors', 'run_snapatac2', dict(input_path=str(reference), output_dir=str(tmp_path / 'graph'),
            function_name='pp.knn', kwargs={'use_rep': 'X_spectral', 'n_neighbors': 3})),
        PlanStep('cluster', 'run_snapatac2', dict(input_path=StepOutputRef('neighbors', 'matrix_path'),
            output_dir=str(tmp_path / 'grouped'), function_name='tl.leiden'), ('neighbors',)),
        PlanStep('score', 'evaluate_cell_clustering', dict(analysis_path=grouped, reference_h5ad_path=grouped,
            label_key='celltype', output_dir=str(tmp_path / 'metrics')), ('cluster',)),
    )
    plan = AgentPlan('shared-native', 'shared-source', 'integration', steps)
    runtime = AgentRuntime(planner=FixedPlanner(plan), registry=build_default_tool_registry(),
                          run_store=FileRunStore(tmp_path / 'store'))
    run = runtime.run(AgentRequest('shared-source', 'Compare the new clusters with reference labels.', {}))
    assert run.status is RunStatus.SUCCEEDED, run.to_dict()
    score = run.steps[-1]
    assert score.verification.passed
    assert score.resolved_arguments['analysis_path'] == score.resolved_arguments['reference_h5ad_path']
    assert score.result['n_cells'] == data.n_obs


@pytest.mark.parametrize(
    "mutation",
    [
        "metric",
        "report_provenance",
        "missing_report",
        "corrupt_report",
        "reference_labels",
        "predicted_labels",
        "analysis_provenance",
        "missing_analysis",
        "corrupt_analysis",
        "missing_reference",
    ],
)
def test_verifier_rejects_stale_corrupt_or_missing_evaluation_evidence(
    tmp_path: Path, mutation: str
) -> None:
    reference, analysis, result, arguments, step = _verification_case(tmp_path)
    report_path = Path(result["report_path"])
    if mutation in {"metric", "report_provenance"}:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if mutation == "metric":
            report["metrics"]["nmi"] = 0.25
        else:
            report["provenance"]["reference_labels_sha256"] = "0" * 64
        report_path.write_text(json.dumps(report), encoding="utf-8")
    elif mutation == "missing_report":
        report_path.unlink()
    elif mutation == "corrupt_report":
        report_path.write_text("not-json", encoding="utf-8")
    elif mutation == "reference_labels":
        source = ad.read_h5ad(reference)
        source.obs.loc[source.obs_names[0], "celltype"] = "b"
        source.write_h5ad(reference)
    elif mutation in {"predicted_labels", "analysis_provenance"}:
        source = ad.read_h5ad(analysis)
        if mutation == "predicted_labels":
            source.obs.loc[source.obs_names[0], "leiden"] = "b"
        else:
            source.uns['agent_native_invocation']['parameters']['resolution'] = 7.
        source.write_h5ad(analysis)
    elif mutation == "missing_analysis":
        analysis.unlink()
    elif mutation == "corrupt_analysis":
        analysis.write_text("not-hdf5")
    elif mutation == "missing_reference":
        reference.unlink()
    verification = verify_step(
        step, arguments, result, build_default_tool_registry()
    )
    assert not verification.passed
