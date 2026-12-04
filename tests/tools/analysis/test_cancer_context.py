from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from agent.application.source_observations import ExistingObject
from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired
from agent.tools._file_identity import file_sha256
from agent.tools.analysis import cancer_context, dna_variants


@pytest.fixture
def cells(tmp_path):
    obs = pd.DataFrame({'diagnosis': ['LUAD', 'BRCA', 'BRCA', 'BRCA', 'COAD'],
                        'population': ['outside', 'immune', 'epithelial', 'immune', 'outside']},
                       index=list('abcde'))
    data = ad.AnnData(np.ones((5, 2)), obs=obs)
    path = tmp_path / 'cells.h5ad'
    data.write_h5ad(path)
    return data, ExistingObject(str(path), file_sha256(path))


def test_training_observes_selected_labels_and_preserves_parent_mapping(cells):
    data, source = cells
    context = SimpleNamespace(existing=lambda _: source)
    args = dict(input_path=source.path, cancer_column='diagnosis')
    with pytest.raises(ScientificInputRequired) as caught:
        cancer_context.prepare_training(args, context, None)
    requirement, = caught.value.requirements
    assert tuple(r['value'] for r in requirement.applicability['multiple_selection']) == ('BRCA', 'COAD', 'LUAD')

    train, ids, parent = cancer_context.training_cells(data, dict(args, cancer_labels=['LUAD', 'BRCA']), None)
    assert train.obs_names.tolist() == list('abcd')
    assert ids == [1, 0, 0, 0]
    assert parent['cancer_label_mapping'] == {'BRCA': 0, 'LUAD': 1}
    _, continued_ids, continued = cancer_context.training_cells(data, dict(args, cancer_labels=['LUAD']), parent)
    assert continued_ids == [1]
    assert continued['cancer_label_mapping'] == parent['cancer_label_mapping']
    with pytest.raises(ValueError, match='supported'):
        cancer_context.training_cells(data, dict(args, cancer_labels=['COAD']), parent)


def test_population_and_cancer_context_are_independent(cells):
    data, source = cells
    options = dict(population_scope='groups', group_column='population', groups=['immune', 'epithelial'])
    positions, populations = dna_variants._populations(data.obs, 'groups', 'population', options['groups'])
    parent = dict(model_type=cancer_context.MODEL_TYPE, cancer_column='diagnosis',
                  cancer_label_mapping={'BRCA': 0, 'LUAD': 1})
    cancer_context.prepare_inference(options, source, parent, positions=positions)
    ids, evidence = cancer_context.inference_cells(data.obs.iloc[positions], options, parent)
    assert ids == [0, 0, 0]
    assert {label: indices.tolist() for label, indices in populations.items()} == {'immune': [0, 2], 'epithelial': [1]}
    assert evidence['cancer_label_counts'] == {'BRCA': 3}
    assert evidence['cancer_column'] == 'diagnosis'
    assert 'cancer_column' not in options
    with pytest.raises(ScientificDiagnostic, match='COAD'):
        cancer_context.prepare_inference(dict(cancer_column='diagnosis'), source, parent)
    with pytest.raises(ScientificDiagnostic, match='no learned cancer embedding'):
        cancer_context.prepare_inference(dict(cancer_label='COAD'), source, parent)
