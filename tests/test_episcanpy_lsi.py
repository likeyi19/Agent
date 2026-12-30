"""Compare native and Agent LSI against independent scikit-learn results."""

import unittest
from unittest.mock import patch

import anndata
import episcanpy as epi
import numpy as np
from scipy.sparse import csr_matrix
from episcanpy.preprocessing import _decomposition
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from runtime.invoke import invoke


class LsiTest(unittest.TestCase):
    def setUp(self):
        self.counts = csr_matrix([
            [1., 0., 2., 0.], [0., 3., 1., 1.], [2., 0., 0., 1.],
            [1., 1., 0., 0.], [0., 1., 2., 3.],
        ])
        self.svd = dict(n_components=2, algorithm="arpack", n_iter=10, random_state=42)

    def run_lsi(self, via_agent, data, options):
        params = {"adata": data, **self.svd, **options}
        if via_agent:
            return invoke({"name": "episcanpy.pp.lsi"}, params)
        return epi.pp.lsi(**params)

    def check_lsi(self, options, *, existing=False, recompute=False):
        key = options.get("tf_idf_layer") or "tf-idf"
        norm = "l1" if recompute else "l2"
        expected = TfidfTransformer(norm=norm).fit_transform(self.counts)
        coordinates = TruncatedSVD(**self.svd).fit_transform(expected)
        for via_agent in (False, True):
            with self.subTest(via_agent=via_agent):
                data = anndata.AnnData(self.counts.copy())
                original_x = data.X
                if existing:
                    data.layers["tf-idf"] = self.counts.copy()
                    if not recompute:
                        data.layers[key] = expected.copy()
                    original_layer = data.layers[key]
                with patch.object(_decomposition, "tfidf", wraps=_decomposition.tfidf) as transform:
                    self.assertIsNone(self.run_lsi(via_agent, data, options))
                    self.assertEqual(transform.call_count, int(recompute))
                self.assertIs(data.X, original_x)
                np.testing.assert_array_equal(data.X.toarray(), self.counts.toarray())
                if not recompute:
                    self.assertIs(data.layers[key], original_layer)
                if key != "tf-idf":
                    np.testing.assert_array_equal(data.layers["tf-idf"].toarray(),
                                                  self.counts.toarray())
                np.testing.assert_allclose(data.layers[key].toarray(), expected.toarray())
                np.testing.assert_allclose(data.obsm["X_lsi"], coordinates, atol=1e-12)

    def test_embedding_correlations(self):
        from scipy.stats import spearmanr
        data = anndata.AnnData(self.counts.copy())
        coords = np.array([[1, 4], [1, 3], [2, 5], [4, 2], [5, 1]])
        data.obsm["X_pca"] = coords
        data.obs["sample"] = ["z", "z", "a", "a", "a"]
        data.obs["depth"] = [4, 2, 5, 1, 3]
        data.uns["correlation_components"] = {"old": True}
        qc = data.obs.depth[::-1].rename("qc")
        with patch.object(epi.pp, "correlation_component", wraps=epi.pp.correlation_component) as native:
            table = invoke({"name":"science.data.clustering.embedding_correlations"},
                           dict(adata=data, use_rep="X_pca", covariates=["depth",qc], sample_key="sample"))
            self.assertEqual(native.call_count, 6)
        self.assertEqual(len(table), 12)
        self.assertEqual(table.component.tolist(), [1, 2]*6)
        np.testing.assert_allclose(table.rho[:2], spearmanr(coords, data.obs.depth).statistic[:-1,-1])
        np.testing.assert_allclose(table.rho[:2], table.rho[2:4])
        self.assertTrue(np.isnan(table.rho[4]))
        self.assertEqual(table.n.tolist(), [5]*4+[2]*4+[3]*4)
        self.assertEqual(data.uns["correlation_components"], {"old":True})
        np.testing.assert_array_equal(data.obsm["X_pca"], coords)
        with self.assertRaisesRegex(ValueError, "缺"):
            invoke({"name":"science.data.clustering.embedding_correlations"},
                   dict(adata=data, use_rep="X_pca", covariates=qc.iloc[1:]))

    def test_missing_default(self):
        self.check_lsi({}, recompute=True)

    def test_reuse_default(self):
        self.check_lsi({}, existing=True)

    def test_explicit_none(self):
        for existing in (False, True):
            with self.subTest(existing=existing):
                self.check_lsi({"tf_idf_layer": None}, existing=existing, recompute=True)

    def test_reuse_custom(self):
        self.check_lsi({"tf_idf_layer": "custom"}, existing=True)

    def test_missing_custom(self):
        for via_agent in (False, True):
            with self.subTest(via_agent=via_agent):
                data = anndata.AnnData(self.counts.copy())
                with self.assertRaises(KeyError) as error:
                    self.run_lsi(via_agent, data, {"tf_idf_layer": "missing"})
                self.assertEqual(error.exception.args, ("missing",))
                self.assertFalse(data.layers)
                self.assertNotIn("X_lsi", data.obsm)
                np.testing.assert_array_equal(data.X.toarray(), self.counts.toarray())
