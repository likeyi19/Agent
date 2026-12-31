"""离线验证数据读取、临时返回值、原生统计与实际图件输入。"""

import sqlite3
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from agent.context import copy_operations, read_context
from agent.interaction import run_batch
from agent.research import save_operations
from llm.planning import Operation
from llm.session import content as model_content
from runtime import inputs
from runtime.invoke import invoke
from runtime_fixture import RuntimeFixture
from science.formats.properties import get_properties, read_properties
from science.formats.readers import read_data
from science.formats.writers import write_data
from science.visualization import configure_fonts, figure_preview
from storage import objects, operations, tasks
from storage.database import ensure_operation_save


class EfficiencyTest(RuntimeFixture, unittest.TestCase):
    def fixture(self):
        import anndata as ad
        x = csr_matrix(([1., 0., 2.], ([0, 1, 2], [1, 0, 2])), shape=(4, 3))
        data = ad.AnnData(x)
        data.obs_names = ["c3", "c2", "c1", "c0"]
        data.obs["sample"] = pd.Categorical(["B", "A", "B", "A"])
        data.obs["score"] = [1., 2., 3., 6.]
        data.var["chrom"] = ["x", "y", "z"]
        data.layers["counts"] = x.copy()
        data.obsm["X_umap"] = np.arange(8).reshape(4, 2)
        data.raw = data
        path = "uploads/check.h5ad"
        data.write_h5ad(self.directory / path)
        record = objects.create_object(self.db, self.cid, "check", path=path,
                                       type="AnnData", format="h5ad")
        return record["id"], data, self.directory / path

    def op(self, name, params, save=True, outputs=None):
        if name not in self.tools:
            self.register_tool(name, {"parameters": {}, "outputs": outputs or {}})
        return operations.create_operation(self.db, self.task, self.tools[name]["id"],
                                           params, save=save)["id"]

    def test_members_and_sparse_counts(self):
        import anndata as ad
        oid, data, path = self.fixture()
        attrs = read_properties(path, "h5ad")["matrices"]
        self.assertEqual(attrs, get_properties(data)["matrices"])
        self.assertEqual(attrs["layers/counts"]["stored"], 3)
        self.assertEqual(attrs["raw/X"]["shape"], [4, 3])
        self.assertEqual(attrs["obsm/X_umap"]["shape"], [4, 2])
        key = self.op("scipy.sparse.csr_matrix.count_nonzero",
                      {"self": {"ref": oid, "field": "layers", "key": "counts"}})
        pos = self.op("numpy.sum", {"a": {"ref": oid, "field": "obs", "key": "score"}})
        with patch.object(ad, "read_h5ad", side_effect=AssertionError), \
                patch.object(csr_matrix, "toarray", side_effect=AssertionError):
            self.run_plan(operations.list_operations(self.db, self.task))
            resolve = inputs.make_input_resolver(self.root, self.directory, self.records,
                                                 {}, {}, {}, whole=set())
            scores = resolve(oid, field="obs", key="score")
            self.assertIs(resolve(oid, field="obs", key="score"), scores)
            pd.testing.assert_series_equal(scores, data.obs["score"])
            self.assertTrue(resolve(oid, field="var_names").equals(data.var_names))
            np.testing.assert_array_equal(resolve(oid, field="obsm", key="X_umap"),
                                          data.obsm["X_umap"])
        self.assertEqual(self.loaded[key], 2)
        self.assertEqual(self.loaded[pos], 12)
        self.assertNotIn(oid, self.loaded)

    def test_temporary_groupby_and_multiindex(self):
        import anndata as ad
        oid, data, _ = self.fixture()
        group = self.op("pandas.DataFrame.groupby", {
            "self": {"ref": oid, "field": "obs"}, "by": "sample", "observed": True}, False)
        self.op("pandas.api.typing.DataFrameGroupBy.describe", {"self": {"ref": group}})
        with patch.object(ad, "read_h5ad", side_effect=AssertionError):
            out, = self.run_plan(operations.list_operations(self.db, self.task))
        self.assertEqual(out["properties"]["csv_axes"], [1, 2])
        retrieve = inputs.make_input_resolver(self.root, self.directory, {out["id"]: out},
                                               {}, {}, {})
        restored = retrieve(out["id"])
        expected = data.obs.groupby("sample", observed=True).describe()
        self.assertEqual(restored.index.tolist(), expected.index.tolist())
        self.assertTrue(restored.columns.equals(expected.columns))
        np.testing.assert_allclose(restored, expected)
        self.assertEqual(restored.loc["A", ("score", "50%")], 4)

    def test_mutation_preserves_parent_and_source(self):
        import anndata as ad
        oid, _, path = self.fixture()
        self.op("science.data.set_anndata_field", {
            "adata": {"ref": oid}, "field": "obs", "key": "score", "value": [5]*4},
            save=False, outputs={"inplace": {"adata": {}}})
        total = self.op("numpy.sum", {"a": {"ref": oid, "field": "obs", "key": "score"}}, False)
        out, = self.run_plan(operations.list_operations(self.db, self.task))
        self.assertEqual(self.loaded[total], 20)
        self.assertEqual(ad.read_h5ad(self.directory / out["path"]).obs.score.sum(), 20)
        self.assertEqual(ad.read_h5ad(path).obs.score.sum(), 12)

    def test_scalar_summary_and_retry(self):
        oid = self.op("numpy.sum", {"a": [1, 2]}, False)
        ctx = read_context(self.db, self.cid)
        task = ctx["tasks"][self.task]
        ctx["plans"][self.task] = plan = operations.list_operations(self.db, self.task)
        op = Operation(id=oid, tool="numpy.sum", parameters=None, save=None, purpose="合计")
        self.assertFalse(save_operations(self.db, self.task, [op], ctx)[0]["save"])
        self.db.commit()
        self.assertEqual(run_batch(self.root, self.chat, task, plan, ctx, {}), [])
        self.assertEqual(plan[0]["result"], 3)
        self.assertEqual(operations.get_operation(self.db, self.task, oid)["execution"]["result"], 3)
        self.assertEqual(objects.list_objects(self.db, self.cid), [])
        retry = tasks.create_task(self.db, self.cid)["id"]
        copy_operations(self.db, self.task, retry, ctx)
        copied = operations.list_operations(self.db, retry)[0]
        self.assertFalse(copied["save"])
        self.assertEqual(copied["purpose"], "合计")
        self.assertNotIn("purpose", copied["parameters"])
        from web.views import view
        steps = view(self.db, self.chat, None, self.root)["tasks"][-1]["steps"]
        self.assertEqual(steps[0]["purpose"], "合计")

    def test_schema_and_recovered_vector(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE operations(id TEXT)")
        db.execute("INSERT INTO operations VALUES ('old')")
        ensure_operation_save(db)
        ensure_operation_save(db)
        self.assertEqual(db.execute("SELECT save,save_inputs,outputs FROM operations").fetchone(), (1,None,None))
        p, kind, fmt = write_data(pd.Series([2, 1], index=["a","b"]), self.directory/"v")
        data = read_data(p, fmt, kind)
        data.sort_values(inplace=True)
        self.assertEqual(data.index.tolist(), ["b","a"])
        self.assertEqual(read_data(p, fmt, kind).tolist(), [2, 1])

    def test_ufunc_binding_and_label_metrics(self):
        tool = {"name": "numpy.logical_and",
                "parameters": {k: {"positional": True} for k in ("x1", "x2")}}
        result = invoke(tool, {"x2": [True, False], "x1": [True, True]})
        np.testing.assert_array_equal(result, [True, False])
        score = invoke({"name": "sklearn.metrics.adjusted_rand_score"},
                       {"labels_true": [0, 0, 1, 1], "labels_pred": [1, 1, 0, 0]})
        self.assertEqual(score, 1.)

    def test_multi_panel_legend_spacing(self):
        import matplotlib.pyplot as plt
        from anndata import AnnData
        from runtime.execute import _invoke

        data = AnnData(np.ones((8, 2)))
        data.obsm["X_umap"] = np.arange(16).reshape(8, 2)
        data.obs["group"] = pd.Categorical(["long external legend entry", "b"]*4)
        data.obs["value"] = np.arange(8)
        gap = []
        for kw in ({"wspace": 0.01}, {}):
            params = dict(adata=data, basis="umap", color=["group", "value"], ncols=2,
                          show=False, return_fig=True, **kw)
            fig = _invoke({"name":"scanpy.pl.embedding"}, params, self.directory)
            self.addCleanup(plt.close, fig)
            a, b = fig.axes[:2]
            renderer = fig.canvas.get_renderer()
            gap.append(b.get_tightbbox(renderer).x0 - a.get_legend().get_window_extent(renderer).x1)
        self.assertLess(gap[0], 0)
        self.assertGreater(gap[1], 0)

    def test_real_png_and_plotly_preview(self):
        import plotly.express as px
        from matplotlib.figure import Figure

        self.assertTrue(configure_fonts(), "需要可显示中文的本机字体")
        fig = Figure()
        fig.subplots().set_title("T细胞与样本 A")
        path = self.directory/"check.png"
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"Glyph .* missing from font.*")
            fig.savefig(path)
        info = {"id": "pic", "format": "png", "task_id": self.task}
        preview = figure_preview(info, path, {})
        self.assertEqual(preview[1], path.read_bytes())
        content = model_content({}, {"pic": preview})
        self.assertEqual(content[-1]["type"], "input_image")
        self.assertTrue(content[-1]["image_url"].startswith("data:image/png;base64,"))
        html = self.directory/"figure.html"
        px.bar(x=["A","B"], y=[2,4]).write_html(html)
        fmt, image = figure_preview(dict(info, format="html"), html, {})
        self.assertEqual(fmt, "png")
        self.assertTrue(image.startswith(b"\x89PNG"))
