"""Supplied group provenance, source identity and parent residual conservation."""
from pathlib import Path

import anndata as ad

from agent.tools._file_identity import file_sha256
from agent.tools.analysis import hierarchical_annotation as owner

from test_production_annotation import application
from test_iterative_annotation import specimen


def test_supplied_memberships_conserve_original_cells(application):
    app, state = application
    run = app.run_store.load(state.revisions[0].run_id)
    output = run.steps[0].result
    h = owner.read_evidence(output['hierarchy_path'],output['hierarchy_sha256'])
    source = ad.read_h5ad(h['source']['path'])
    assert h['grouping']['origin']=='user_supplied'
    first = [b for b in h['branches'] if b['parent'] is None]
    assert sorted(p for b in first for p in b['positions']) == list(range(source.n_obs))
    for node in first:
        positions = [i for i,g in enumerate(source.obs[h['grouping']['groupby']]) if g == node['cluster']]
        assert node['positions'] == positions and node['grouping_binding'] is None
    owner.verify_h5ad(output['annotated_h5ad_path'], h)
    assert file_sha256(h['source']['path'])==h['source']['sha256']


def test_same_cell_names_in_unrelated_source_do_not_authorize_activity(specimen, tmp_path):
    app, activity, prepare = specimen
    _, original = prepare('original')
    input_path = original.steps[0].arguments['input_path']
    other = ad.read_h5ad(input_path)
    other.uns['unrelated_input'] = True
    path = tmp_path/'unrelated.h5ad'
    other.write_h5ad(path)
    request, plan = prepare('wrong-source',input_path=str(path),input_sha256=file_sha256(path),
                            activity_path=activity,maximum_levels=1)
    result = app.runtime.run_prepared(request,plan)
    assert result.status.value == 'FAILED'
    assert result.steps[0].error.code == 'NATIVE_FUNCTION_PUBLICATION_INVALID'
    assert not Path(plan.steps[0].arguments['output_dir'],'manifest.json').exists()
