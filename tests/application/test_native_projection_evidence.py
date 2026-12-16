"""Presentation may consume verified native plots without inventing coordinate evidence."""
from types import SimpleNamespace as NS

import pytest

from agent.application.dialogue_evidence import figure_metadata
from agent.application.scientific_dialogue import _figure_relationships
from agent.tools._file_identity import file_sha256
from agent.tools.analysis.cell_representation import PROJECT


def test_delivered_pair_requires_selected_publication_and_requested_fields(tmp_path):
    from agent.application.native_delivery import _coordinate_figures
    from agent.application.visualization_selection import native_coordinate_plots

    path = tmp_path / 'coordinate-source'
    path.write_bytes(b'accepted coordinates')
    sha = file_sha256(path)
    step = NS(tool_name=PROJECT, result=dict(analysis_path=str(path), analysis_sha256=sha))
    counts = dict(Input=3, Prediction=6, Measured=2)
    facts = dict(method='Joint UMAP', state_counts=counts, plotted_rows=11, draw_order='seeded permutation')
    evidence = _coordinate_figures(step, dict(provenance=facts))
    output = dict(name='projected', revision_id='version', run_id='run', step_id='project',
                  accepted_step_sha256='a'*64)
    figures = [dict(metadata=dict(kind='native', figure_id=name, manifest_sha256='b'*64,
                                  sources=[dict(output=output)], **row)) for name, row in evidence.items()]
    fields = [dict(labels='coordinates', fields=['result:'+key]) for key in ('condition','state')]
    drawing = dict(layout='separate', colorings=fields)
    matched, delivery = native_coordinate_plots(figures, drawing, output)
    assert delivery['visualization'] == 'delivered'
    assert [row['figure_id'] for row in delivery['plots']] == ['condition.png','state.png']
    state = NS(revisions=[NS(revision_id='version')])
    rows = _figure_relationships(state, figures, matched)
    assert len(rows) == 2
    for row in rows:
        assert row['shared_projection'] and row['satisfies_request']
        assert row['coordinate_reused'] is False and row['projection'] == facts
        assert row['coordinates'] == dict(sha256=sha, field='obsm:X_umap')
    for key in ('run_id', 'step_id', 'accepted_step_sha256'):
        assert native_coordinate_plots(figures, drawing, {**output, key:'other'}) == ((), {})
    for request in (dict(drawing, layout='panels'), dict(drawing, colorings=[]),
                    dict(drawing, colorings=[dict(labels='other', fields=['result:state'])])):
        assert native_coordinate_plots(figures, request, output) == ((), {})
    assert native_coordinate_plots(figures[:1], drawing, output) == ((), {})
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='identity mismatch'):
        _coordinate_figures(step, dict(provenance=facts))


def test_historical_recolor_and_missing_evidence_are_distinct():
    locator = dict(name='saved', revision_id='version', run_id='old', step_id='embed',
                   accepted_step_sha256='a'*64, output_key='analysis_path')
    source = dict(accepted_output=locator, role='coordinates', field='obsm:X_umap',
                  integrity=dict(sha256='c'*64))
    record = dict(figure_id='state.png', figure_kind='native', source_step_ids=['embed'],
                  source_artifacts=[source])
    overlay = dict(record, presentation=dict(delivery='accepted_cell_overlay',
                   correspondence=dict(basis='ordered', n_cells=11, cell_order_sha256='d'*64)))
    figures = [dict(metadata=figure_metadata(value, manifest_sha256=sha*64))
               for value, sha in ((record, 'a'), (overlay, 'b'))]
    unknown, reused = _figure_relationships(NS(revisions=[NS(revision_id='version')]), figures, figures[1:])
    assert not unknown['satisfies_request']
    assert not {'coordinates', 'coordinate_reused', 'shared_projection'} & unknown.keys()
    assert reused['satisfies_request'] and reused['coordinate_reused'] is True
    assert reused['coordinates'] == dict(sha256='c'*64, field='obsm:X_umap')
    assert 'shared_projection' not in reused
