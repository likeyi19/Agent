"""科研展示与原生执行交接。只使用小型合成输入。"""
from types import SimpleNamespace
from unittest.mock import patch
import json
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from catalog import registered
from science.visualization import figure_scope
from runtime.inputs import make_input_resolver
from runtime_fixture import RuntimeFixture
from science import progress
from science.data.clustering import search_leiden_resolution
from science.visualization import panel_palette
from science.visualization.flows import plot_label_overlap
from storage import catalog, objects, operations
from web.views import running


class ModelDisplay(RuntimeFixture, unittest.TestCase):
    def test_sparse_attributes_and_literal_key(self):
        data = ad.AnnData(sparse.csr_matrix([[0, 4], [2, 0]]))
        data.obs["a.b"] = ["X", "Y"]
        path = "uploads/data.h5ad"
        data.write_h5ad(self.directory / path)
        resolve = make_input_resolver(self.root, self.directory,
            {"o": dict(type="AnnData", format="h5ad", path=path)}, {}, {}, {}, whole=set())
        with patch("runtime.inputs.read_data", side_effect=AssertionError("full read")):
            np.testing.assert_array_equal(resolve("o", field="X.data"), [4, 2])
            self.assertEqual(resolve("o", field="X.shape", key=1), 2)
            self.assertEqual(resolve("o", field="obs", key="a.b").tolist(), ["X", "Y"])

    def test_progress_after_consumption_and_scope(self):
        op = self.add("math.sqrt", x=1)
        operations.update_operation(self.db, self.task, op, status="running")
        job = SimpleNamespace(running=True, id="test", after=(0, 0), cancelled=False)
        events = []
        token = progress.observer.set(events.append)
        self.addCleanup(progress.observer.reset, token)
        with progress.operation(op):
            rows = progress.batches([10, 20, 30])
            self.assertEqual(next(rows), 10)
            self.assertFalse(events)
            self.assertEqual(list(rows), [20, 30])
        self.assertEqual(events[-1], ("progress", (op, 1)))
        job.progress = events[0][1]
        self.assertAlmostEqual(running(self.db, self.chat, job, self.root)["steps"][0]["progress"], 1/3)
        job.progress = ("other", 1)
        self.assertNotIn("progress", running(self.db, self.chat, job, self.root)["steps"][0])

    def test_training_progress_uses_history(self):
        op = self.add("math.sqrt", x=1)
        operations.update_operation(self.db, self.task, op, status="running", parameters={"out_dir":"training"})
        folder = self.directory / "training/completed"
        folder.mkdir(parents=True)
        (folder / "training_summary.json").write_text(json.dumps(dict(
            phase="training", executed_iterations=30, requested_iterations=100)))
        job = SimpleNamespace(running=True, id="test", after=(0, 0), cancelled=False)
        status = running(self.db, self.chat, job, self.root)
        self.assertEqual(status["steps"][0]["progress"], .30)

    def test_heatmap_shared_scale_and_denominators(self):
        counts = pd.DataFrame([[2, 1, 0], [0, 1, 0]], index=["A", "B"])
        with figure_scope():
            fig = plot_label_overlap(counts, normalize="both")
        self.assertEqual(len(fig.axes), 3)
        a, b = [ax.collections[0].get_array().reshape(2, 3) for ax in fig.axes[:2]]
        np.testing.assert_allclose(a.sum(axis=1), 1)
        np.testing.assert_allclose(b.sum(axis=0)[:2], 1)
        self.assertTrue(b.mask[:, 2].all())
        self.assertAlmostEqual(a[0, 1], 1/3)
        self.assertAlmostEqual(b[0, 1], 1/2)
        self.assertEqual([ax.collections[0].get_clim() for ax in fig.axes[:2]], [(0,1), (0,1)])

    def test_independent_native_heatmaps(self):
        catalog.insert_tools(self.db, registered())
        adata = ad.AnnData(obs=pd.DataFrame({"a": ["a","b","b"], "b": ["1","2","3"]}, index=list("ABC")))
        adata.write_h5ad(self.directory/"uploads/labels.h5ad")
        obj = objects.create_object(self.db, self.cid, "labels", type="AnnData", format="h5ad", path="uploads/labels.h5ad")
        for x, y in (("a","b"),("b","a")):
            key = next(t["id"] for t in registered() if t["name"]=="episcanpy.pl.overlap_heatmap")
            operations.create_operation(self.db, self.task, key, dict(adata={"ref":obj["id"]}, key_1=x,key_2=y,norm=True))
        plan = operations.list_operations(self.db, self.task)
        files = self.run_plan(plan)
        self.assertEqual(len(files),2)
        left, right = [self.loaded[o["id"]].figure for o in plan]
        self.assertIsNot(left, right)
        self.assertEqual([len(f.axes) for f in (left,right)], [2,2])

    def test_leiden_writeback(self):
        data = ad.AnnData(obs=pd.DataFrame(index=list("abcd")))
        data.obsp["connectivities"] = sparse.csr_matrix(np.kron(np.eye(2), [[0,1],[1,0]]))
        result = search_leiden_resolution(data, 2, resolutions=[.5], inplace=True, key_added="groups")
        self.assertNotIn("labels", result)
        self.assertEqual(data.obs.groups.nunique(),2)
        self.assertEqual(data.uns["groups"]["params"]["resolution"], .5)
        result = search_leiden_resolution(data, 3, resolutions=[.5], inplace=True)
        self.assertIs(result["matched"], False)
        self.assertNotIn("leiden", data.obs)

    def test_native_figure_saved_once(self):
        tool = next(t for t in registered() if t["name"].endswith(".plot_correlation_violin"))
        catalog.insert_tools(self.db, [tool])
        operations.create_operation(self.db, self.task, tool["id"],
            dict(correlations={"cells":[.1,.2,.4]},output_file="cells.svg"))
        out, = self.run_plan(operations.list_operations(self.db, self.task))
        self.assertEqual(out["format"], "svg")

    def test_training_defaults(self):
        from agent.interaction import missing_parameters
        from runtime.functions import describe_function
        tool = describe_function(next(t for t in registered() if t["name"].endswith(".fine_tune_foundation_model")))
        op = dict(id="train", tool_id=tool["id"], parameters={"method":"epiagent","steps":1000})
        fields = missing_parameters([op], {tool["id"]:tool}, review=True)
        self.assertEqual(fields["train","batch_size"]["initial"], 2)
        self.assertEqual(fields["train","steps"]["initial"], 1000)
        self.assertEqual(fields["train","learning_rate"]["initial"], 5e-5)
        op["parameters"].update(method="epizoo", native_options={"lr":.0003})
        fields = missing_parameters([op], {tool["id"]:tool}, review=True)
        self.assertEqual(fields["train","learning_rate"]["initial"], .0003)

    def test_palette(self):
        adata = ad.AnnData(obs=pd.DataFrame({"ref":["A","B"], "pred":["B","C"], "cluster":["0","1"]},index=["a","b"]))
        adata.uns["ref_colors"] = ["#123456","#abcdef"]
        colors = panel_palette(adata, ["ref","pred","cluster"])
        self.assertEqual(colors["B"], "#abcdef")
        self.assertEqual(len(set(colors.values())), 5)
