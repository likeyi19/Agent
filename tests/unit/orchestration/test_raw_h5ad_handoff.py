"""Qualified H5AD publications use one file interface; consumers own suitability."""
import pytest
from agent.orchestration import build_default_tool_registry


@pytest.mark.parametrize('producer,key', [
    ('run_snapatac2','matrix_path'),
    ('run_episcanpy','matrix_path'),
    ('annotate_scATAC_cell_types', 'annotated_h5ad_path'),
])
def test_published_matrix_can_feed_spectral_without_intermediate_inspection(producer, key):
    registry = build_default_tool_registry()
    output, = (o for o in registry.get(producer).semantic_planning.producer_ports if o.name == 'dataset')
    assert registry.get('run_snapatac2').input_ports['dataset'].output_fields(output)['input_path'] == key



@pytest.mark.parametrize('producer,key', [
    ('run_snapatac2','matrix_path'),
    ('run_episcanpy','matrix_path'),
    ('annotate_scATAC_cell_types', 'annotated_h5ad_path'),
])
def test_published_matrix_can_feed_read_only_inspection(producer, key):
    registry = build_default_tool_registry()
    output, = (o for o in registry.get(producer).semantic_planning.producer_ports if o.name == 'dataset')
    assert registry.get('inspect_scATAC').input_ports['dataset'].output_fields(output)['path'] == key
