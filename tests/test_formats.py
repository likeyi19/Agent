"""Native scientific file contents and metadata."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import rustworkx as rx
import scanpy as sc
import snapatac2 as snap
from scipy import sparse

from science.formats.readers import read_data
from science.formats.writers import write_data


MEME = """MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

MOTIF M1
letter-probability matrix: alength= 4 w= 3 nsites= 10 E= 0
1 0 0 0
0 1 0 0
0 0 1 0
"""


class FormatTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.target = self.root / "result"

    def save(self, value, kind, fmt):
        path, actual, extension = write_data(value, self.target)
        self.assertEqual((path, actual, extension),
                         (self.target.with_suffix("." + fmt), kind, fmt))
        self.assertGreater(path.stat().st_size, 0)
        return path

    def round_trip(self, value, kind, fmt):
        return read_data(self.save(value, kind, fmt), fmt, kind)

    def test_anndata(self):
        data = anndata.AnnData(sparse.csr_matrix(np.eye(2)))
        data.obs["score"] = [1, 2]
        data.obsm["embedding"] = np.eye(2)
        actual = self.round_trip(data, "AnnData", "h5ad")
        pd.testing.assert_frame_equal(actual.obs, data.obs)
        np.testing.assert_array_equal(actual.X.toarray(), data.X.toarray())
        np.testing.assert_array_equal(actual.obsm["embedding"], data.obsm["embedding"])

    def backed(self):
        data = snap.AnnData(filename=self.root / "backed.h5ad", X=np.eye(2))
        data.obs_names = ["a", "b"]
        data.var_names = ["x", "y"]
        return data

    def test_backed(self):
        data = self.backed()
        self.addCleanup(data.close)
        actual = self.round_trip(data, "AnnData", "h5ad")
        np.testing.assert_array_equal(actual.X, np.eye(2))
        self.assertEqual(list(actual.obs_names), ["a", "b"])
        self.assertEqual(list(actual.var_names), ["x", "y"])

    def test_dataset(self):
        dataset = snap.AnnDataSet([("one", self.backed())], filename=self.root / "set.h5ad")
        self.addCleanup(dataset.close)
        actual = self.round_trip(dataset, "AnnData", "h5ad")
        np.testing.assert_array_equal(actual.X, np.eye(2))
        self.assertEqual(list(actual.obs["sample"]), ["one", "one"])

    def test_arrays(self):
        for shape, kind in [((3,), "vector"), ((2, 3), "matrix"), ((2, 2, 2), "array")]:
            value = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
            actual = self.round_trip(value, kind, "npy")
            self.assertEqual(actual.dtype, value.dtype)
            np.testing.assert_array_equal(actual, value)
        values = np.array(["a", None, 1, False], dtype=object)
        self.assertEqual(self.round_trip(values, "array", "json"), values.tolist())

    def test_sparse(self):
        for cls in (sparse.csr_matrix, sparse.csc_array):
            value = cls([[0, 1], [2, 0]])
            actual = self.round_trip(value, "matrix", "npz")
            self.assertIs(type(actual), cls)
            np.testing.assert_array_equal(actual.toarray(), value.toarray())

    def test_tables(self):
        frame = pd.DataFrame({"score": [1, 2], "label": ["A", "B"]}, index=["a", "b"])
        pd.testing.assert_frame_equal(self.round_trip(frame, "table", "csv"), frame)
        pd.testing.assert_series_equal(self.round_trip(frame.score, "vector", "csv"), frame.score)
        table = pl.DataFrame({"score": [1, 2], "label": ["A", "B"]})
        self.assertTrue(self.round_trip(table, "table", "parquet").equals(table))
        series = table["score"]
        self.assertTrue(self.round_trip(series, "vector", "parquet").equals(series))

    def test_json_and_text(self):
        for value, kind in [(False, "boolean"), (np.bool_(True), "boolean"),
                            (0, "integer"), (np.int64(6), "integer"),
                            (1.5, "number"), (np.float32(2.5), "number"),
                            ({"a": [None, np.int32(3)]}, "dict"), ([1, "x"], "array")]:
            actual = self.round_trip(value, kind, "json")
            self.assertEqual(actual, value)
            expected = value.item() if isinstance(value, np.generic) else value
            self.assertIs(type(actual), type(expected))
        self.assertEqual(self.round_trip("细胞\n", "string", "txt"), "细胞\n")

    def test_graph(self):
        graph = rx.PyDiGraph()
        for name, score in [("TF", np.float32(0.25)), ("gene", None)]:
            node = snap.tl.NodeData()
            node.id, node.type, node.regr_fitness = name, "feature", score
            graph.add_node(node)
        link = snap.tl.LinkData()
        link.distance, link.cor_score = np.int64(12), -0.5
        link.label, link.regr_score = None, None
        graph.add_edge(0, 1, link)
        actual = self.round_trip(graph, "PyDiGraph", "json")
        self.assertEqual(actual.edge_list(), [(0, 1)])
        for original, restored in zip(graph.nodes() + graph.edges(),
                                      actual.nodes() + actual.edges(), strict=True):
            self.assertIs(type(restored), type(original))
            self.assertEqual(vars(restored), vars(original))

    def test_plots(self):
        self.addCleanup(plt.close, "all")
        figure, ax = plt.subplots()
        ax.plot([1, 2])
        data = anndata.AnnData(np.eye(3))
        data.obs["group"] = ["a", "a", "b"]
        plot = sc.pl.dotplot(data, ["0", "1"], groupby="group", return_fig=True, show=False)
        for value in (figure, ax, plot):
            self.assertTrue(self.save(value, "figure", "png").read_bytes().startswith(b"\x89PNG"))
        html = self.save(go.Figure(go.Scatter(y=[1, 2])), "figure", "html").read_text()
        self.assertIn("Plotly.newPlot", html)
        self.assertIn('"y":[1,2]', html)

    def test_plotly_mixed_legends(self):
        import plotly.express as px
        from science.visualization import _plotly_spec
        fig = px.scatter(x=[1, 2], y=[3, 4], color=[0.1, 0.2], symbol=["a", "b"])
        spec = _plotly_spec(self.save(fig, "figure", "html"))
        self.assertEqual(spec["layout"]["legend"]["orientation"], "h")
        self.assertLess(spec["layout"]["legend"]["y"], 0)
        fig = px.scatter(x=[1, 2], y=[3, 4], color=[0.1, 0.2], symbol=["a", "b"])
        fig.update_layout(legend_x=0.4)
        self.save(fig, "figure", "html")
        self.assertEqual(fig.layout.legend.x, 0.4)
        self.assertIsNone(fig.layout.legend.orientation)

    def test_meme(self):
        path = self.root / "input.meme"
        path.write_text(MEME)
        motif, = read_data(path, "meme", "motif")
        self.assertIsInstance(motif, snap.PyDNAMotif)
        self.assertEqual(motif.id, "M1")
        self.assertGreater(motif.info_content(), 0)
