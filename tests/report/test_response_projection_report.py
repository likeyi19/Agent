"""Verified joint UMAP reports over miniature synthetic prediction publications."""
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from agent.orchestration import build_default_tool_registry, verify_run, verify_step
from agent.report import build_analysis_evidence, build_analysis_report, verify_analysis_report
from agent.schemas import (AgentPlan, AgentRunResult, PlanStep, RunStatus, StepExecutionResult,
                           StepOutputRef, StepStatus)
from agent.tools._file_identity import file_closure
from agent.tools.analysis import cell_representation as rep, response_projection
from agent.tools.analysis.sequence_prediction import write


def prediction_fixture(root, tool):
    """Supply fixed vectors and a synthetic parent, without a model or inference."""
    from PIL import Image
    pt = tool == rep.PT_PREDICT
    folder = root / 'prediction'
    folder.mkdir()
    arguments = dict(input_path=str(root / 'input.h5ad'), output_dir=str(folder), species='human',
        method='epiagent', assembly='hg38', trained_model_path=str(root / 'model.json'),
        trained_model_sha256='b' * 64)
    if pt:
        arguments['target_genes'] = ['A', 'B']
    controls = np.arange(12, dtype='float32').reshape(3, 4)
    vectors = np.tile(controls, (2 if pt else 1, 1))
    data = ad.AnnData(np.zeros((len(vectors), 2)))
    if pt:
        data.obs['query_cell_id'] = ['x', 'y', 'z'] * 2
        data.obs['target_gene'] = ['A'] * 3 + ['B'] * 3
    family = 'pt' if pt else 'osp'
    data.uns['matrix_semantics'] = family + '_predicted_tfidf'
    data.uns[family + '_prediction'] = dict(source_sha256='a' * 64, query_stimulated_label='stimulated')
    data.obsm['X_epiagent_control' if pt else 'X_epiagent_resting'] = vectors
    data.obsm['X_epiagent_' + family] = vectors + 1
    data.write_h5ad(folder / 'predicted.h5ad')
    Image.new('RGB', (8, 8)).save(folder / (family + '-signal.png'))
    pub = rep.OWNERS[tool].publication
    result = dict(status='success', method='epiagent', species='human', n_cells=len(data), runtime_seconds=1.)
    manifest = dict(arguments=arguments, contract=pub.contract, profile=pub.profile, result=result,
        native_completion='succeeded', files=file_closure(folder.iterdir()), sources=[], execution_identity=None,
        provenance=dict(seed=3, checkpoint_sha256='b' * 64, baseline_unavailable=True))
    sha = write(folder / 'manifest.json', manifest)
    return arguments, pub.verify_publication(folder / 'manifest.json', expected_sha256=sha)


@pytest.mark.parametrize('prediction', [rep.PT_PREDICT, rep.OSP_PREDICT])
@pytest.mark.parametrize('combined', [False, True])
def test_joint_response_report(tmp_path, monkeypatch, prediction, combined):
    registry = build_default_tool_registry()
    arguments, parent = prediction_fixture(tmp_path, prediction)
    steps, results = [], []

    def add(step, args, result, dependencies):
        verified = verify_step(step, args, result, registry, dependency_results=dependencies)
        assert verified.passed, verified
        steps.append(step)
        results.append(StepExecutionResult(step.step_id, step.tool_name, StepStatus.SUCCEEDED,
                                           1, args, result, verified))

    if combined:
        add(PlanStep('predict', prediction, arguments), arguments, parent, {})
    output = tmp_path / 'joint'
    args = dict(input_path=parent['analysis_path'], output_dir=str(output))
    if combined:
        reference = tmp_path / 'observed.h5ad'
        ad.AnnData(np.ones((2, 2))).write_h5ad(reference)
        args.update(reference_path=str(reference), include_measured=True)
        monkeypatch.setattr(response_projection, 'measured', lambda *_: (
            ['p', 'q'], ['A', 'B'] if prediction == rep.PT_PREDICT else 'stimulated',
            np.ones((2, 4)), 'c' * 64))
    # Stand in only for the joint fit. Exercise the native population, drawing,
    # file publication and verification code with deterministic coordinates.
    def coordinates(vectors, states, ids, seed):
        return dict(coordinates=np.vstack(vectors)[:, :2], n_neighbors=3, method='Joint UMAP')
    monkeypatch.setattr(response_projection, 'state_projection', coordinates)
    result = response_projection.execute(args, None)
    states = ad.read_h5ad(output / 'states.h5ad')
    assert states.obs.state.nunique() == (3 if combined else 2)
    assert (states.obs.state == 'Input').sum() == 3
    assert (states.obs.state == 'Prediction').sum() == parent['n_cells']
    assert result['n_cells'] == len(states)
    assert all((output / name).is_file() for name in ('state.png', 'condition.png'))
    source = StepOutputRef('predict', 'analysis_path') if combined else args['input_path']
    add(PlanStep('project', rep.PROJECT, dict(args, input_path=source), ('predict',) if combined else ()),
        args, result, {'predict': parent} if combined else {})
    plan = AgentPlan('plan', 'request', 'fixture', tuple(steps))
    run = AgentRunResult('request:run', 'request', RunStatus.SUCCEEDED, False, plan=plan, steps=tuple(results),
                         verification=verify_run(plan, tuple(results)))
    evidence = build_analysis_evidence(run, tmp_path / 'evidence', registry=registry)
    report = build_analysis_report(run, evidence, tmp_path / 'report', registry=registry)
    text = Path(report['report_path']).read_text()
    assert 'Measured and predicted cell states projected together in a shared UMAP.' in text
    assert 'Joint response UMAP 1' in text
    assert verify_analysis_report(run, evidence, report, registry=registry).passed
    (output / 'condition.png').write_bytes(b'changed')
    assert not verify_analysis_report(run, evidence, report, registry=registry).passed
