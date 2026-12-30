"""从分支或外部样本信息构建特征对照，独立核对方向、分母和缺失层。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from catalog import tools
from runtime_fixture import RuntimeFixture
from science.data.features import compare_features, summarize_feature_contrasts
from storage import catalog, objects, operations


def hgnc_fixture(path):
    table = pd.DataFrame([
        ["HGNC:1", "x", "ENSG000001", "a|shared", "old", "Approved"],
        ["HGNC:2", "y", "ENSG000002", "shared|x", "former", "Approved"],
        ["HGNC:3", "z", "ENSG000003", "", "old", "Entry Withdrawn"],
    ], columns=["hgnc_id", "symbol", "ensembl_gene_id", "alias_symbol", "prev_symbol", "status"])
    table["entrez_id"] = ""
    table.to_csv(path, sep="\t", index=False)
    return path


class Comparison(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1.0, 9.0, 0.0], [2.0, 0.0, 2.0], [0.0, 0.0, 2.0], [2.0, 2.0, 0.0]])
        self.a = ad.AnnData(csr_matrix(self.x))
        self.a.obs_names = list("abcd")
        self.a.var_names = list("xyz")
        self.a.obs["g"] = [1, 0, 1, 0]
        self.a.obs["s"] = pd.Categorical(["B", "B", "A", "C"], categories=list("ABCZ"))

    def test_screen_background_uses_matched_weights_before_transform(self):
        # 前两个目标匹配同一个对照，第二层为单一对照。
        x = np.array([[1, 0], [4, 2], [0, 3], [0, 12], [0, 50], [100, 100]], dtype=np.uint32)
        for matrix in (x, csr_matrix(x)):
            a = ad.AnnData(matrix)
            a.obs["g"] = list("aaabbb")
            a.obs["s"] = list("XXYXXY")
            a.obs["q"] = [1, 1, 1, 1, 5, 1]
            for scale in (None, 10000):
                frame = compare_features(a, "g", "a", strata="s", match_on="q", n_neighbors=1,
                                         aggregate=True, target_sum=scale)
                bg = frame.attrs["comparison_background"]
                self.assertAlmostEqual(bg["group_mean_total"], 10/3)
                self.assertAlmostEqual(bg["reference_mean_total"], 224/3)
                self.assertAlmostEqual(bg["group_mean_detected"], 4/3)
                self.assertAlmostEqual(bg["reference_mean_detected"], 4/3)
                self.assertEqual(bg["target_sum"], scale)
                self.assertEqual(bg["min_effective_reference"], 1)
                np.testing.assert_array_equal(a.to_df().values, x)
            a.obs["s"] = a.obs.g
            frame = compare_features(a, "g", "a", strata="s", aggregate=True, target_sum=10000)
            self.assertIsNone(frame.attrs["comparison_background"]["group_mean_total"])
            self.assertTrue(summarize_feature_contrasts(frame).empty)

    def test_bidirectional_screen(self):
        # 反向对比、重复索引、缺失请求和权重反转都不能混入同一个排名。
        df = pd.DataFrame(dict(feature=["a","b","c","d","e","f",None], group=1, reference=0,
                              n_compared=15, comparable_strata=3,
                              positive_strata=[1,0,2,1,3,0,0], negative_strata=[2,3,1,2,0,0,0],
                              fraction_positive_strata=[0,0,0,0,0,3,0], fraction_negative_strata=[0,0,0,0,3,0,0],
                              equal_delta_mean=[1,-1,2,-2,3,0,np.nan],
                              delta_mean=[1,-1,-3,-1,2,0,np.nan],
                              without_largest_delta_mean=[1,-1,4,2,1,0,np.nan],
                              equal_delta_fraction=[0,0,0,0,-.4,.3,np.nan],
                              delta_fraction=[0,0,0,0,-.4,.3,np.nan],
                              without_largest_delta_fraction=[0,0,0,0,-.4,.3,np.nan]), index=[0]*7)
        copy = df.copy()
        result = summarize_feature_contrasts([df, df], n=1)
        for number in (1, 2):
            part = result[result.contrast == number].set_index("feature")
            self.assertEqual(set(part.index), {"d","e"})
            self.assertEqual(part.loc["d","pattern"], "weight_reversal")
            self.assertEqual(part.loc["e","direction"], "higher")
        all_rows = summarize_feature_contrasts(df).set_index("feature")
        self.assertEqual(all_rows.loc["a","pattern"], "mixed")
        self.assertEqual(set(all_rows[all_rows.pattern == "weight_reversal"].index), set("cd"))
        df2 = df.iloc[[4]].assign(without_largest_delta_mean=-1e-16, positive_strata=1)
        self.assertEqual(summarize_feature_contrasts(df2).pattern.item(), "no_opposite")
        other = summarize_feature_contrasts(df, metric="fraction")
        self.assertEqual(set(other.feature), set("ef"))
        self.assertTrue(other.rank_fraction.eq(1).all())
        pd.testing.assert_frame_equal(copy, df)
        with self.assertRaisesRegex(ValueError, "aggregate"):
            summarize_feature_contrasts(compare_features(self.a, "g", 1))
        for strata in (None, "s"):
            result = summarize_feature_contrasts(compare_features(self.a, "g", 1, strata=strata, aggregate=True))
            self.assertTrue(result.pattern.eq("unassessed").all())

    def test_aliases_and_unavailable_features(self):
        ref = hgnc_fixture(Path(self.enterContext(TemporaryDirectory())) / "genes.tsv")
        result = compare_features(self.a, "g", 1, 0, ["old", "x", "shared", "no", "former", "x"],
                                  hgnc=ref, target_sum=100)
        expected = compare_features(self.a, "g", 1, 0, ["x", "y"], target_sum=100,
                                    hgnc=ref.with_name("not-read.tsv"))
        ok = result.dropna(subset=["feature"])
        self.assertEqual(ok.feature.tolist(), ["x", "y"])
        self.assertIn("old", ok.requested_feature.iloc[0])
        np.testing.assert_allclose(ok.delta_mean, expected.delta_mean)
        missing = result[result.feature.isna()]
        self.assertEqual(missing.requested_feature.tolist(), ["shared", "no"])
        self.assertEqual(missing.feature_match.tolist(), ["ambiguous", "missing"])
        self.assertTrue(missing.delta_mean.isna().all())
        with self.assertRaisesRegex(KeyError, "ambiguous"):
            compare_features(self.a, "g", 1, features=["shared", "no"], hgnc=ref)
        a = self.a.copy()
        a.var_names = ["ENSG000001.5", "old", "shared"]
        self.assertEqual(compare_features(a, "g", 1, features="x", hgnc=ref).feature.item(),
                         "ENSG000001.5")
        a.var_names = ["a", "old", "shared"]
        with self.assertRaisesRegex(KeyError, "ambiguous"):
            compare_features(a, "g", 1, features="x", hgnc=ref)
        a.var_names = ["shared", "other", "third"]
        with self.assertRaisesRegex(KeyError, "ambiguous"):
            compare_features(a, "g", 1, features="y", hgnc=ref)

    def test_stratified_sensitivity(self):
        # 三个可比层，另一个目标层没有对照。最大可比层均值升高，检出比例下降。
        a = ad.AnnData(csr_matrix([[6],[0],[0],[1],[0],[2],[0],[1],[3],[3],[3],[3]]))
        a.obs["g"] = list("aaabababaaaa")
        a.obs["s"] = list("111122334444")
        for matrix in (a.X, a.X.toarray()):
            a.X = matrix
            r = compare_features(a,"g","a","b",strata="s",aggregate=True).iloc[0]
            self.assertEqual((r.n_group,r.n_compared,r.comparable_strata,r.attrs["comparison_background"]["largest_comparable_n"]),(9,5,3,3))
            self.assertEqual((r.positive_strata,r.fraction_negative_strata,r.fraction_unavailable_strata),(1,3,1))
            np.testing.assert_allclose([r.delta_mean,r.equal_delta_mean,r.without_largest_delta_mean],
                                       [0,-2/3,-1.5],atol=1e-12)
            np.testing.assert_allclose([r.delta_fraction,r.equal_delta_fraction,r.without_largest_delta_fraction],
                                       [-.8,-8/9,-1])
            for part in (a[4:8],a[:4],a[[0,1,2,5]]):
                row=compare_features(part,"g","a","b",strata="s",aggregate=True).iloc[0]
                self.assertTrue(np.isnan(row.without_largest_delta_mean))
            self.assertTrue(np.isnan(row.equal_delta_mean))

    def test_direction_counts(self):
        x = ad.AnnData(csr_matrix([[2, 1], [1, 2], [1, 0], [2, 0], [0, 3], [0, 3], [2, 0], [0, 2]]))
        x.var_names = ["x", "y"]
        x.obs["g"] = list("abababab")
        x.obs["s"] = list("aabbccde")
        x.obs["qc"] = range(8)
        fields = ["positive_strata", "negative_strata", "tied_strata", "unavailable_strata"]
        for match in (None, "qc"):
            for pooled in (True, False):
                r = compare_features(x, "g", "a", "b", ["y", "x", "missing"], strata="s",
                                     match_on=match, aggregate=pooled)
                for gene, counts in [("x", [1, 1, 1, 2]), ("y", [0, 1, 2, 2])]:
                    self.assertTrue(r.loc[r.feature == gene, fields].eq(counts).all().all())
                self.assertEqual(r.feature.isna().sum(), 1)
                self.assertTrue(r.loc[r.feature.isna(), fields].isna().all().all())
                self.assertEqual(len(r), 3 if pooled else 11)

    def test_full_axis_depth_sparse_and_dense(self):
        for counts in [self.x.copy(), csr_matrix(self.x)]:
            self.a.layers["raw_counts"] = counts
            r = compare_features(self.a, "g", 1, 0, ["z", "x"], layer="raw_counts", target_sum=100)
            self.assertEqual(list(r.feature), ["z", "x"])
            expected = np.log1p(self.x / self.x.sum(axis=1, keepdims=True) * 100)
            np.testing.assert_allclose(
                r.delta_mean, (expected[::2] - expected[1::2]).mean(axis=0)[[2, 0]]
            )
            np.testing.assert_allclose(r.delta_fraction, [0.0, -0.5])
            np.testing.assert_equal(ad.AnnData(counts).to_df().values, self.x)
        self.assertEqual(compare_features(self.a, "g", 0, 1).feature.tolist(), list("xyz"))

    def test_external_members_and_unpaired_samples(self):
        g = self.a.obs.g.iloc[::-1]
        r = compare_features(self.a, g, 1, 0, "x", self.a.obs.s).set_index("by_s")
        self.assertEqual(set(r.index), set("ABC"))
        self.assertEqual(r.loc["B", "delta_mean"], -1)
        self.assertEqual(r.loc["C", "n_group"], 0)
        self.assertEqual(r.loc["A", "n_reference"], 0)
        self.assertTrue(r.loc[["A", "C"], "delta_fraction"].isna().all())
        self.assertEqual(r.loc["A", "fraction_group"], 0)
        q = compare_features(self.a, g.loc[["c", "d"]], 1, 0, pd.Series(["x"]))
        self.assertEqual(q.delta_mean.item(), -2)

    def test_pooled_labels_and_control_coverage(self):
        labels = pd.Series(list("abcd"), index=self.a.obs_names)
        union = compare_features(self.a, labels, ["a","c"], ["b","d"], strata="s", aggregate=True)
        actual = compare_features(self.a, "g", 1, 0, strata="s", aggregate=True)
        pd.testing.assert_frame_equal(union.iloc[:, 3:], actual.iloc[:, 3:])
        self.assertEqual(union.attrs["comparison_background"]["min_effective_reference"], 1)
        self.a.obs["s"] = ["a", "b", "a", "c"]
        gap = compare_features(self.a, labels, ["a","c"], ["b","d"], strata="s", aggregate=True)
        self.assertEqual(gap.attrs["comparison_background"]["largest_stratum_group"], 2)
        self.assertEqual(gap.attrs["comparison_background"]["largest_stratum_reference"], 0)
        self.assertTrue(gap.delta_mean.isna().all())
        for groups, refs in [(["a","b"], "b"), ("a", []), ("a", ["b","z"])]:
            with self.assertRaises(ValueError):
                compare_features(self.a, labels, groups, refs)

    def test_multiple_strata_and_ambiguous_names(self):
        self.a.obs["donor"] = ["a_b", "a_b", "a", "a"]
        self.a.obs["bin"] = ["c", "c", "b_c", "b_c"]
        r = compare_features(self.a, "g", 1, 0, "x", ["donor", self.a.obs.bin])
        self.assertEqual(r.delta_mean.tolist(), [-1, -2])
        with self.assertRaises(ValueError):
            compare_features(self.a, "g", 1, 2)
        with self.assertRaises(ValueError):
            compare_features(self.a, "g", 1, 0, strata=self.a.obs.bin.iloc[1:])
        with self.assertRaises(ValueError):
            compare_features(self.a, self.a.obs.g.rename(index={"a": "missing"}), 1, 0)
        with self.assertRaises(KeyError):
            compare_features(self.a, "g", 1, 0, ["missing"])


class RuntimeComparison(RuntimeFixture, unittest.TestCase):
    def test_background_and_shortlist_in_runtime(self):
        a = ad.AnnData(csr_matrix([[2, 0], [0, 1], [4, 2], [0, 3]]))
        a.obs["g"], a.obs["s"] = list("abab"), list("ccdd")
        a.write_h5ad(self.directory / "uploads/a.h5ad")
        matrix = objects.create_object(self.db, self.cid, "a", type="AnnData", format="h5ad",
                                       path="uploads/a.h5ad")["id"]
        compare = "science.data.features.compare_features"
        summarize = "science.data.features.summarize_feature_contrasts"
        self.tools.update({name: tools()[name] for name in (compare, summarize)})
        catalog.insert_tools(self.db, list(self.tools.values()))
        first = self.add(compare, adata={"ref": matrix}, groupby="g", group="a", strata="s",
                         target_sum=10000, aggregate=True)
        self.add(summarize, contrasts=[{"ref": first}], n=1)
        results = self.run_plan(operations.list_operations(self.db, self.task))
        table = next(r for r in results if r["name"] == summarize)
        self.assertAlmostEqual(table["properties"]["comparison_background"]["group_mean_total"], 4.)
        saved = pd.read_csv(self.directory / table["path"])
        self.assertEqual(set(saved.direction), {"higher", "lower"})
        from runtime.inputs import make_input_resolver
        original = next(r for r in results if r["name"] == compare)
        load = make_input_resolver(self.root, self.directory, {original["id"]:original}, {}, {}, {})
        reopened = load(original["id"])
        self.assertNotIn("min_effective_reference", reopened)
        self.assertIn("n_compared", reopened)
        self.assertEqual(summarize_feature_contrasts(reopened).attrs["comparison_background"],
                         table["properties"]["comparison_background"])

    def test_partial_panel_saved_with_evidence(self):
        a = ad.AnnData(csr_matrix([[2], [1], [1], [2]]))
        a.var_names = ["x"]
        a.obs["g"], a.obs["s"] = list("abab"), list("ccdd")
        a.write_h5ad(self.directory / "uploads/a.h5ad")
        matrix = objects.create_object(self.db, self.cid, "a", type="AnnData", format="h5ad",
                                       path="uploads/a.h5ad")["id"]
        hgnc_fixture(self.directory / "uploads/h.tsv")
        ref = objects.create_object(self.db, self.cid, "h", type="table", format="tsv",
                                    path="uploads/h.tsv")["id"]
        name = "science.data.features.compare_features"
        self.tools[name] = tools()[name]
        catalog.insert_tools(self.db, [self.tools[name]])
        self.add(name, adata={"ref": matrix}, groupby="g", group="a", strata="s", features=["old", "no"],
                 hgnc={"ref": ref, "as_path": True})
        (result,) = self.run_plan(operations.list_operations(self.db, self.task))
        df = pd.read_csv(self.directory / result["path"])
        self.assertEqual(df.feature_match.tolist(), ["hgnc", "hgnc", "missing"])
        self.assertEqual(df.requested_feature.tolist(), ["old", "old", "no"])
        self.assertEqual(df.positive_strata.dropna().tolist(), [1, 1])
        self.assertEqual(df.negative_strata.dropna().tolist(), [1, 1])

    def test_external_obs_from_other_object(self):
        def upload(name, data):
            path = f"uploads/{name}.h5ad"
            data.write_h5ad(self.directory / path)
            return objects.create_object(
                self.db, self.cid, name, type="AnnData", format="h5ad", path=path
            )["id"]

        a = ad.AnnData(csr_matrix([[3, 1], [0, 4], [2, 2]]))
        matrix = upload("activity", a)
        a.obs["sample"] = ["one", "one", "two"]
        a.obs["cluster"] = ["01", "02", "03"]
        cells = upload("cells", a[::-1].copy())
        name = "science.data.features.compare_features"
        tool = tools()[name]
        catalog.insert_tools(self.db, [tool])
        self.tools[name] = tool
        self.add(
            name,
            adata={"ref": matrix},
            groupby={"ref": cells, "field": "obs", "key": "cluster"},
            group="01",
            reference="02",
            strata={"ref": cells, "field": "obs", "key": "sample"},
        )
        (result,) = self.run_plan(operations.list_operations(self.db, self.task))
        df = pd.read_csv(self.directory / result["path"], dtype={"group": str})
        self.assertEqual(df.delta_mean.tolist(), [3, -3])
        self.assertEqual(df.group.tolist(), ["01", "01"])
        self.assertEqual(df.by_sample.tolist(), ["one", "one"])
