"""小型合成数据，核对拆分语义、原生组合与运行时交付。"""

import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

from agent.information import inspect_objects
from runtime_fixture import RuntimeFixture
from science.data import set_anndata_field, split_anndata, subset_anndata
from science.formats.properties import result_value
from storage import objects, operations


def example():
    data = ad.AnnData(csr_matrix(np.arange(36).reshape(12, 3)))
    data.obs_names = [f"c{i}" for i in range(12)]
    data.var_names = ["x", "y", "z"]
    data.obs["sample"] = pd.Categorical(["B", "A", "C"] * 4, categories=list("ABCD"))
    data.obs["depth"] = np.arange(12)
    data.layers["counts"] = data.X.copy()
    data.obsm["coords"] = np.arange(24).reshape(12, 2)
    return data


class DataTest(unittest.TestCase):
    def test_axis_alignment_and_write(self):
        data = example()
        mask = (data.obs.depth >= 10).iloc[::-1]
        out = subset_anndata(data, obs=mask, var=["z", "x"])
        self.assertEqual(out.obs_names.tolist(), ["c10", "c11"])
        np.testing.assert_array_equal(out.layers["counts"].toarray(), [[32, 30], [35, 33]])
        np.testing.assert_array_equal(out.obsm["coords"], [[20, 21], [22, 23]])
        set_anndata_field(out, "obs", pd.Series({"c11": 1, "c10": 2}), "score")
        self.assertEqual(out.obs.score.tolist(), [2, 1])
        self.assertNotIn("score", data.obs)
        set_anndata_field(out, "obsm", [[1, 2], [3, 4]], "new")
        self.assertEqual(out.obsm["new"].shape, (2, 2))
        with self.assertRaises(ValueError):
            set_anndata_field(out, "obs", out.obs.iloc[::-1])

    def test_observed_groups_and_explicit_remainder(self):
        data = example()
        result = split_anndata(data, method="groupwise", field="sample", n_subsets=3)
        parts = list(result["subsets"].values())
        self.assertEqual([p.obs["sample"].iloc[0] for p in parts], list("BAC"))
        self.assertEqual(parts[0].obs_names.tolist(), ["c0", "c3", "c6", "c9"])
        result = split_anndata(data, "groupwise", "sample", groups=[["C", "B"], None],
                               names=["train", "test"])
        self.assertEqual(result["subsets"]["test"].obs.depth.tolist(), [1, 4, 7, 10])
        table = result["assignments"]
        self.assertEqual(table["position"].tolist(), list(range(12)))
        self.assertEqual(table["subset_name"].tolist(), ["train", "test", "train"] * 4)
        for kwargs in (dict(groups=[["A"], ["A", "C"]]), dict(n_subsets=4)):
            with self.assertRaises(ValueError):
                split_anndata(data, "groupwise", "sample", **kwargs)

    def test_random_allocation(self):
        data = example()
        result = split_anndata(data, proportions=[1, 1, 3])
        expected, _ = train_test_split(np.arange(12), train_size=3, random_state=42)
        parts = list(result["subsets"].values())
        self.assertEqual([part.n_obs for part in parts], [3, 2, 7])
        np.testing.assert_array_equal(parts[0].obs.depth, np.sort(expected))
        table = split_anndata(data, "stratified", "sample", counts=[6, None])["assignments"]
        self.assertTrue((pd.crosstab(table.subset_name, table.label) == 2).all().all())
        table = split_anndata(data, "groupwise", "sample", counts=[1, 2])["assignments"]
        self.assertEqual(table.groupby("label", observed=True).subset_name.nunique().tolist(), [1]*3)
        self.assertEqual(table.subset_ordinal.value_counts().sort_index().tolist(), [4, 8])

    def test_complete_table_results(self):
        data = pd.DataFrame({"fragments": range(80), "TSSe": np.arange(80) / 10})
        data.index.name = "cell"
        stats = data.groupby(data.index % 2).describe()
        for value in (stats, data, data["TSSe"]):
            table = value.to_frame() if isinstance(value, pd.Series) else value
            with self.subTest(shape=table.shape):
                self.assertEqual(result_value(value), {
                    "shape": list(table.shape),
                    "preview_csv": table.to_csv(na_rep="<missing>"),
                })


class DataRuntimeTest(RuntimeFixture, unittest.TestCase):
    def test_complete_figure_error(self):
        figure = {"type": "figure", "path": "plot.html", "properties": {}}
        message = "渲染出错 " * 60 + "详细原因"
        with patch("agent.information.figure_preview", side_effect=ValueError(message)):
            values = inspect_objects(self.root, self.chat, {"fig": figure},
                                     ["fig"], {}, content=True)
        self.assertEqual(values["fig"]["preview_unavailable"], message)

    def test_mask_split_write_and_figure(self):
        path = "uploads/small.h5ad"
        example().write_h5ad(self.directory / path)
        src = objects.create_object(self.db, self.cid, "data", type="AnnData", format="h5ad", path=path)
        ref = {"ref": src["id"]}
        depth = dict(ref, field="obs", key="depth")
        a = self.add("operator.ge", a=depth, b=2)
        b = self.add("operator.lt", a=depth, b=8)
        mask = self.add("operator.and_", a={"ref": a}, b={"ref": b})
        sub = self.add("science.data.subset_anndata", adata=ref, obs={"ref": mask})
        self.register_tool("science.data.set_anndata_field", {
            "parameters": {}, "outputs": {"inplace": {"adata": {}}}
        })
        self.add("science.data.set_anndata_field", adata={"ref": sub}, field="obs", key="flag", value=True)
        split = self.add("science.data.split_anndata", adata={"ref": sub}, method="groupwise", field="sample")
        self.add("plotly.express.histogram", data_frame={"ref": split, "key": "assignments"},
                 x="subset_name", color="label")
        rows = self.run_plan(operations.list_operations(self.db, self.task))
        files = [r for r in rows if r["type"] == "AnnData"]
        self.assertEqual(sorted(r["properties"]["shape"][0] for r in files), [2, 2, 2, 6])
        for row in files:
            restored = ad.read_h5ad(self.directory / row["path"])
            self.assertTrue(restored.obs["flag"].all())
        self.assertNotIn("flag", ad.read_h5ad(self.directory / path).obs)
        self.assertEqual(sum(r["type"] == "table" for r in rows), 1)
        figure, = [self.directory / r["path"] for r in rows if r["type"] == "figure"]
        self.assertIn("Plotly.newPlot", figure.read_text())
