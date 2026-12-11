import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.application.turn_decisions import NativeArgument, admit_scientific_argument, ground_registered_argument
from agent.orchestration import build_default_tool_registry
from agent.tools._file_identity import file_sha256
from agent.tools.analysis.native_matrix import SCANPY
from agent.tools.analysis.peak_h5ad import read_axis_names

from test_execution_consolidation import _scanpy_runtime


@pytest.mark.parametrize('literal,expected', [('3%', .03), ('7％', .07), ('0.07', .07)])
def test_fraction_literal_is_grounded_and_scoped(literal, expected):
    text = f'选取至少{literal}细胞中可及的位点。'
    registry = build_default_tool_registry()
    spec = registry.get('run_scanpy').optional_arguments['minimum_cell_proportion']
    row = ground_registered_argument(dict(tool='run_scanpy', argument='minimum_cell_proportion',
        literal=literal, evidence=text, native_function='pp.filter_genes'), text, registry)
    assert admit_scientific_argument(NativeArgument(**row), text, spec) == expected


@pytest.mark.parametrize('n,subset_size,proportion,minimum', [
    (100, None, .07, 7), (2034, None, .03, 62), (7, None, 0, 0), (7, None, 1, 7), (100, 60, .07, 5),
])
def test_native_prevalence_filter_preserves_values_and_exact_axes(tmp_path, monkeypatch, n, subset_size,
                                                                 proportion, minimum):
    _scanpy_runtime(monkeypatch)
    path = tmp_path / 'source.h5ad'
    features = ['peak-Z', 'peak-C', 'peak-D', 'peak-A', 'peak-B']
    values = np.zeros((n, len(features)), dtype=np.float32)
    values[:max(0, minimum-1), 0] = 9
    values[:minimum, 1] = 2
    values[:, 2] = -3
    values[:min(n, minimum+1), 3] = 1
    cells = [f'cell-{i}' for i in range(n, 0, -1)]
    ad.AnnData(sparse.csr_matrix(values), obs=pd.DataFrame(index=cells),
               var=pd.DataFrame(index=features)).write_h5ad(path)
    before = file_sha256(path)
    arguments = dict(input_path=str(path), output_dir=str(tmp_path / 'filtered'),
                     function_name='pp.filter_genes', minimum_cell_proportion=proportion)
    if subset_size is not None:
        arguments['cell_subset'] = {'positions': list(range(subset_size))}
    result = SCANPY._execute(arguments)
    effective_values = values[:subset_size]
    selection = (effective_values > 0).sum(axis=0) >= minimum
    assert read_axis_names(result['matrix_path'], 'var') == np.asarray(features)[selection].tolist()
    filtered = ad.read_h5ad(result['matrix_path'])
    assert filtered.obs_names.tolist() == cells[:subset_size]
    np.testing.assert_array_equal(filtered.X.toarray(), effective_values[:, selection])
    assert result['source_identity']['sha256'] == file_sha256(path) == before
    evidence = result['parameters']['feature_selection']
    assert evidence['min_cells'] == minimum and evidence['n_observations'] == len(effective_values)
    assert evidence['minimum_cell_proportion'] == proportion
