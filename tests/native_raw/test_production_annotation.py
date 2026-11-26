"""Opt-in registered Phase 8B application evidence and delivery regression."""
import hashlib
import os
from pathlib import Path

import anndata as ad
import pytest

from agent.application import InteractiveAgentApplication, ResearchAgentApplication
from agent.application.annotation_delivery import accepted_annotations
from agent.application.matrix_delivery import MatrixDownloadPreparer
from agent.application.structured_parameters import result_parameters
from agent.orchestration.prior_outputs import bind_output, validate_binding
from agent.tools.analysis import hierarchical_annotation as owner


@pytest.fixture
def application():
    fixture = os.environ.get('ICTA_PHASE8B_ACCEPTED_FIXTURE')
    if os.environ.get('RUN_RAW_NATIVE_QUALIFICATION') != '1' or not fixture:
        pytest.skip('Opt-in accepted Phase 8B native fixture')
    app = ResearchAgentApplication(Path(fixture)/'workspace')
    return app, app.sessions.load('phase8b')


def test_real_result_figures_downloads_and_level_presentation(application, tmp_path, monkeypatch):
    app, state = application
    revision = state.revisions[0]
    run = app.run_store.load(revision.run_id)
    step, = [s for s in run.steps if s.tool_name == owner.TOOL]
    result = step.result
    assert step.verification.artifact_authority['schema_version'] == 2
    hierarchy = owner.read_evidence(result['hierarchy_path'], result['hierarchy_sha256'])
    assert result['levels_reached'] == 2
    assert len(hierarchy['branches']) > 1
    assert hierarchy['interpretation']['q3_threshold'] == 0.7
    from agent.report.annotation import method_facts
    from agent.report.analysis_report import render_annotation_facts
    methods = method_facts(result)
    assert methods['residual_inheritance'] == {'populations': 1, 'cells': 60}
    assert '60 cells kept their parent identity' in render_annotation_facts(methods)
    assert not any(op['native_result']['function_name'] == 'snapatac2.tl.diff_test' for op in hierarchy['operations'])
    binding = bind_output(app.run_store, app.registry, revision.run_id, step.step_id, 'dataset')
    validate_binding(binding, store=app.run_store, registry=app.registry, integrity=True)

    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda *a,**kw: pytest.fail('Delivery repeated science'))
    service = InteractiveAgentApplication(app._workspace.root, model_profiles=(), default_profile_id=None)
    fig = {a.figure['kind'] for a in service.revision('phase8b', revision.revision_id).artifacts if a.figure}
    assert {'annotation_composition', 'annotation_hierarchy'} <= fig
    final = owner.presentation_data(result['manifest_path'],result['manifest_sha256'])
    first = owner.presentation_data(result['manifest_path'],result['manifest_sha256'],level=1)
    assert final['cells'] == first['cells']
    outputs = accepted_annotations(app.sessions, 'phase8b', revision, state.turn('annotation'), revision.outputs[0])
    assert {a.reference.filename for a in outputs} == set(owner.DELIVERY_FILES)
    for artifact in outputs:
        download = MatrixDownloadPreparer().prepare(artifact)
        try:
            raw = b''.join(download.iter_chunks())
            assert hashlib.sha256(raw).hexdigest() == download.sha256
            if artifact.reference.filename == 'annotated.h5ad':
                path = tmp_path/'download.h5ad'
                path.write_bytes(raw)
                observed = ad.read_h5ad(path)
                assert observed.obs_names.tolist() == final['cells']
                assert observed.obs['cell_type_final'].notna().all()
        finally:
            download.close()
    fields = result_parameters(app.sessions, 'phase8b', revision.revision_id)
    assert {p['argument'] for p in fields['steps'][0]['parameters']} == {'maximum_levels','species','tissue'}
    assert any(s['native_function']=='tl.leiden' for s in fields['steps'])
    assert app.runtime.resume(run.run_id).status.value == 'SUCCEEDED'
