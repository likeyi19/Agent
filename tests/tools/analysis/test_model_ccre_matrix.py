from hashlib import sha256

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.tools.data.model_ccre_matrix import measured_input, prepare_matrix


def test_many_to_many_projection_preserves_signals_cells_and_half_open_boundaries(tmp_path):
    source = ad.AnnData(sparse.csr_matrix([[200, 66, 3], [0, 10, 0]], dtype='uint8'),
        obs=pd.DataFrame({'sample':['b','a']}, index=['c2','c1']),
        var=pd.DataFrame(index=['chr1:0-10','chr1:7-19','chr2:0-8']))
    bed = tmp_path/'ccre.bed'
    bed.write_text('chr1\t10\t16\nchr2\t8\t20\nchr1\t5\t9\nchr2\t0\t1\n')
    projected, route = prepare_matrix(source, bed, assembly='hg38', reference_assembly='hg38')
    assert route == 'summed_peak_signal'
    np.testing.assert_array_equal(projected.X.toarray(), [[66,0,266,3],[10,0,10,0]])
    pd.testing.assert_frame_equal(projected.obs, source.obs)
    ordered, route = prepare_matrix(projected, bed, assembly='hg38', reference_assembly='hg38')
    assert ordered is projected
    reverse, route = prepare_matrix(projected[:,::-1], bed, assembly='hg38', reference_assembly='hg38')
    assert route == 'reordered_cCRE_matrix'
    np.testing.assert_array_equal(reverse.X.toarray(), projected.X.toarray())


@pytest.mark.parametrize(('observed', 'declared', 'accepted'), [
    (None, None, True),
    ('normalized', 'fragment_counts', False),
    ('imputed', 'peak_counts', False),
    (None, 'fragment_counts', True),
    ('binary_accessibility', None, True),
])
def test_ordered_features_use_known_or_numerically_compatible_accessibility(tmp_path, observed, declared, accepted):
    data = ad.AnnData(sparse.csr_matrix([[0.0], [1.0]]),
                      obs=pd.DataFrame(index=['zero', 'observed']),
                      var=pd.DataFrame(index=['chr1:5-10']))
    if observed is not None:
        data.uns['matrix_semantics'] = observed
    path = tmp_path / 'matrix.h5ad'
    data.write_h5ad(path)
    bed = tmp_path / 'vocabulary.bed'
    bed.write_text('chr1\t5\t10\n')
    args = (path, sha256(path.read_bytes()).hexdigest(),
            {'path': str(bed), 'sha256': sha256(bed.read_bytes()).hexdigest()})
    options = dict(context=None, assembly='hg38', reference_assembly='hg38',
                   declared_measurement=declared)
    if accepted:
        matrix, route, *_ = measured_input(*args, **options)
        assert route == 'ordered_cCRE_matrix'
        assert matrix.obs_names.equals(data.obs_names)
        np.testing.assert_array_equal(matrix.X.toarray(), data.X.toarray())
    else:
        with pytest.raises(ValueError, match='requires measured accessibility'):
            measured_input(*args, **options)


def test_unlabelled_fractional_values_are_not_admitted_by_alignment(tmp_path):
    data = ad.AnnData(sparse.csr_matrix([[0.75]]), var=pd.DataFrame(index=['chr1:5-10']))
    path = tmp_path / 'matrix.h5ad'
    data.write_h5ad(path)
    bed = tmp_path / 'vocabulary.bed'
    bed.write_text('chr1\t5\t10\n')
    with pytest.raises(ValueError, match='requires count-like accessibility'):
        measured_input(path, sha256(path.read_bytes()).hexdigest(), {'path': str(bed)}, context=None,
                       assembly='hg38', reference_assembly='hg38')


def test_reordered_model_counts_leave_original_annotations_and_layers_intact(tmp_path):
    data = ad.AnnData(sparse.csr_matrix([[9, 4], [7, 5]]),
                      obs=pd.DataFrame(index=['c2', 'c1']),
                      var=pd.DataFrame({'rank': [2, 1]}, index=['chr1:10-12', 'chr1:5-6']))
    data.layers['measured'] = data.X.copy()
    data.obsm['embedding'] = np.eye(2)
    path, bed = tmp_path/'input.h5ad', tmp_path/'features.bed'
    data.write_h5ad(path)
    bed.write_text('chr1\t5\t6\nchr1\t10\t12\n')
    for original in (None, data):
        selected, route, *_ = measured_input(path, sha256(path.read_bytes()).hexdigest(),
            {'path': str(bed)}, context=None, assembly='hg38', reference_assembly='hg38',
            declared_measurement='peak_counts', original=original)
        assert route == 'reordered_cCRE_matrix'
        assert selected.obs_names.equals(data.obs_names)
        assert selected.var['rank'].tolist() == [1, 2]
        np.testing.assert_array_equal(selected.X.toarray(), [[4, 9], [5, 7]])
    np.testing.assert_array_equal(data.layers['measured'].toarray(), [[9, 4], [7, 5]])
    np.testing.assert_array_equal(data.obsm['embedding'], np.eye(2))


def test_undeclared_counts_recheck_changed_source_and_keep_only_model_identities(tmp_path):
    from agent.tools._file_identity import file_sha256, snapshot
    from agent.tools.data.model_ccre_matrix import prepared_count_like

    path, bed = tmp_path/'cells.h5ad', tmp_path/'vocabulary.bed'
    bed.write_text('chr1\t5\t10\n')
    data = ad.AnnData(np.array([[1.], [2.]]), var=pd.DataFrame(index=['chr1:5-10']),
                      uns=dict(assembly='hg38', unrelated=np.ones(100), frequency_sha256='f', vocabulary_sha256='v'))
    data.write_h5ad(path)

    def load():
        return measured_input(path, file_sha256(path), {'path': str(bed)}, context=None,
                              assembly='hg38', reference_assembly='hg38')[0]

    assert prepared_count_like(path, snapshot(path))
    counts = load()
    assert counts.uns['frequency_sha256'] == 'f' and counts.uns['vocabulary_sha256'] == 'v'
    assert 'unrelated' not in counts.uns
    data.X[1, 0] = 0.25
    data.write_h5ad(path)
    assert not prepared_count_like(path, snapshot(path))
    with pytest.raises(ValueError, match='count-like'):
        load()
