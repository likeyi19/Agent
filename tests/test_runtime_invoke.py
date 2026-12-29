"""Native invocation tests using synthetic inputs and temporary storage."""

import inspect
import unittest
from copy import deepcopy
from functools import singledispatch

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from runtime.invoke import invoke


def call(function, **parameters):
    return invoke({"name": f"{__name__}.{function.__name__}"}, parameters)


def arguments(first, /, second=2, third=3, *, flag=True):
    return first, second, third, flag


def positional_defaults(a=1, b=2, /):
    return a, b


def required_then_default(first, second=2, /):
    return first, second


def collect(mapping, **options):
    return mapping, options


def mutate(values):
    values.append(1)


def identity(value):
    return value


def fail_once(events):
    events.append("called")
    raise TypeError("inside native body")


@singledispatch
def dispatch(value):
    return "default"


@dispatch.register(int)
def _(value):
    return "integer"


def sample():
    import anndata
    return anndata.AnnData(np.array([[1., 3.], [2., 4.], [5., 1.]]))


class InvokeTest(unittest.TestCase):
    def test_argument_kinds_and_defaults(self):
        self.assertEqual(call(arguments, flag=False, second=0, first=None, third=[]),
                         (None, 0, [], False))
        self.assertEqual(call(arguments, first=1, third=9), arguments(1, third=9))
        self.assertEqual(call(arguments, first=1), arguments(1))
        self.assertEqual(call(arguments, first=1, second=2, third=3, flag={}),
                         (1, 2, 3, {}))

    def test_omitted_positional_only_default(self):
        self.assertEqual(call(positional_defaults, b=9), positional_defaults(1, 9))

    def test_missing_required_positional_only_with_later_value(self):
        with self.assertRaises(TypeError):
            call(required_then_default, second=9)

    def test_mapping_and_expanded_keywords(self):
        mapping = {"nested": []}
        params = {"mapping": mapping, "options": {"zero": 0, "empty": {}}, "direct": False}
        original = deepcopy(params)
        result = invoke({"name": f"{__name__}.collect"}, params)
        self.assertIs(result[0], mapping)
        self.assertEqual(result[1], {"zero": 0, "empty": {}, "direct": False})
        self.assertEqual(params, original)
        self.assertIs(params["mapping"], mapping)

    def test_identity_mutation_and_exact_returns(self):
        for value in (object(), (1, 2), {"a": 1}, None):
            self.assertIs(call(identity, value=value), value)
        values = []
        params = {"values": values}
        self.assertIsNone(invoke({"name": f"{__name__}.mutate"}, params))
        self.assertIs(params["values"], values)
        self.assertEqual(values, [1])

    def test_singledispatch(self):
        self.assertEqual(call(dispatch, value=0), "integer")
        self.assertEqual(call(dispatch, value=None), "default")

    def test_uninspectable_builtin(self):
        with self.assertRaises(ValueError):
            inspect.signature(dict)
        self.assertEqual(invoke({"name": "builtins.dict"}, {"a": 1}), {"a": 1})

    def test_body_type_error_propagates_once(self):
        events = []
        with self.assertRaisesRegex(TypeError, "^inside native body$"):
            call(fail_once, events=events)
        self.assertEqual(events, ["called"])

    def test_python_argument_errors(self):
        with self.assertRaisesRegex(TypeError, "missing.*first"):
            call(arguments)
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'unknown'"):
            call(arguments, first=1, unknown=2)
        with self.assertRaisesRegex(TypeError, "multiple values.*'x'"):
            call(collect, mapping={}, x=1, options={"x": 2})


class ScientificInvokeTest(unittest.TestCase):
    def test_sparse_tfidf_and_lsi(self):
        import anndata
        import episcanpy as epi
        from scipy.sparse import csr_matrix

        data = anndata.AnnData(csr_matrix([
            [1., 0., 2., 0.], [0., 3., 1., 1.], [2., 0., 0., 1.],
            [1., 1., 0., 0.], [0., 1., 2., 3.],
        ]))
        expected = data.copy()
        for name, native, options in [
            ("episcanpy.pp.tfidf", epi.pp.tfidf, {}),
            ("episcanpy.pp.lsi", epi.pp.lsi, {"n_components": 2}),
        ]:
            params = {"adata": data, **options}
            self.assertIsNone(native(expected, **options))
            self.assertIsNone(invoke({"name": name}, params))
            self.assertIs(params["adata"], data)
            self.assertEqual(params.keys(), {"adata", *options})
            np.testing.assert_array_equal(data.X.toarray(), expected.X.toarray())
            np.testing.assert_allclose(data.layers["tf-idf"].toarray(),
                                       expected.layers["tf-idf"].toarray())
        np.testing.assert_allclose(data.obsm["X_lsi"], expected.obsm["X_lsi"])

    def test_episcanpy_binarize(self):
        import episcanpy as epi

        data, expected = sample(), sample()
        result = invoke({"name": "episcanpy.pp.binarize"}, {"adata": data, "copy": True})
        direct = epi.pp.binarize(expected, copy=True)
        self.assertIsNot(result, data)
        np.testing.assert_array_equal(result.X, direct.X)
        np.testing.assert_array_equal(data.X, expected.X)

    def test_normalize_and_log_in_place(self):
        import scanpy as sc
        data, expected = sample(), sample()
        self.assertIsNone(invoke({"name": "scanpy.pp.normalize_total"}, {"adata": data}))
        self.assertIsNone(sc.pp.normalize_total(expected))
        np.testing.assert_allclose(data.X, expected.X)
        self.assertIsNone(invoke({"name": "scanpy.pp.log1p"}, {"data": data}))
        self.assertIsNone(sc.pp.log1p(expected))
        np.testing.assert_allclose(data.X, expected.X)
        self.assertEqual(data.uns, expected.uns)

    def test_copy_returns_and_obs_df(self):
        import scanpy as sc
        for name, native, key in [
            ("scanpy.pp.log1p", sc.pp.log1p, "data"),
            ("scanpy.pp.scale", sc.pp.scale, "data"),
            ("scanpy.pp.normalize_total", sc.pp.normalize_total, "adata"),
        ]:
            with self.subTest(name=name):
                data, expected = sample(), sample()
                result = invoke({"name": name}, {key: data, "copy": True})
                self.assertIsNot(result, data)
                np.testing.assert_allclose(result.X, native(expected, copy=True).X)
                np.testing.assert_array_equal(data.X, expected.X)
        frame = invoke({"name": "scanpy.get.obs_df"}, {"adata": result, "keys": ["1", "0"]})
        pd.testing.assert_frame_equal(frame, sc.get.obs_df(result.copy(), keys=["1", "0"]))

    def test_scanpy_native_kwargs(self):
        import scanpy as sc
        data, expected = sample(), sample()
        for item in (data, expected):
            item.obsm["X_pca"] = item.X.copy()
        ax, comparison = Figure().subplots(), Figure().subplots()
        result = invoke({"name": "scanpy.pl.pca"}, {
            "adata": data, "ax": ax, "show": False, "kwargs": {"alpha": 0.4},
        })
        direct = sc.pl.pca(expected, ax=comparison, show=False, alpha=0.4)
        self.assertIs(result, ax)
        self.assertIs(direct, comparison)
        self.assertEqual(ax.collections[0].get_alpha(), 0.4)
        self.assertEqual(ax.collections[0].get_alpha(), comparison.collections[0].get_alpha())
        np.testing.assert_allclose(ax.collections[0].get_offsets(), comparison.collections[0].get_offsets())
