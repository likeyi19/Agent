"""对照证据、保守报告和原结果复用。"""

import json
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from catalog import tools
from runtime.functions import describe_function
from runtime_fixture import RuntimeFixture
from storage import catalog, objects, operations
from agent.information import table_contents
from science.annotation import annotate_scATAC_cell_types
from science.annotation.evidence import inspect_annotation
from science.annotation.review import _drop_feature, report_annotation, review_annotation
from science.data.features import compare_features


class Review(RuntimeFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.marker = self.root / "marker.sqlite"
        db = sqlite3.connect(self.marker)
        db.executescript("""
        CREATE TABLE species(species_id, species_name);
        INSERT INTO species VALUES ('NCBITaxon:9606','Homo sapiens');
        CREATE TABLE cl_terms(cl_id,cl_name);
        INSERT INTO cl_terms VALUES ('p','Parent'),('a','A'),('b','B');
        CREATE TABLE cl_hierarchy(child_cl_id,parent_cl_id);
        INSERT INTO cl_hierarchy VALUES ('a','p'),('b','p');
        CREATE TABLE cell_types(cell_type_id,cell_type_name,cl_id,cl_relation);
        INSERT INTO cell_types VALUES ('1','A','a','equivalent'),('2','B','b','equivalent');
        CREATE TABLE genes(gene_id,gene_symbol,ncbi_gene_id,ensembl_gene_ids,hgnc_id,mgi_id,
                           uniprot_ids,gene_aliases,previous_symbols,gene_tax_id);
        INSERT INTO genes VALUES ('x','X',NULL,NULL,NULL,NULL,NULL,'[]','[]','9606'),
                                 ('y','Y',NULL,NULL,NULL,NULL,NULL,'[]','[]','9606');
        CREATE TABLE marker_support(species_id,scope_key,cell_type_id,gene_id,record_count,reference_count);
        INSERT INTO marker_support VALUES ('NCBITaxon:9606','ALL','1','x',5,2),
                                          ('NCBITaxon:9606','ALL','2','y',1,1);
        """)
        db.close()
        self.data = ad.AnnData(csr_matrix([[8, 1], [7, 1], [0, 9], [2, 9], [1, 1]]))
        self.data.var_names = ["X", "Y"]
        self.data.obs["group"] = ["g", "g", "h", "h", "-1"]
        self.data.obs["sample"] = ["s", "t", "s", "s", "u"]
        self.data.obs["qc"] = [2, 1, 2, 6, 0]

    def run_initial(self, review=None, data=None):
        return annotate_scATAC_cell_types(
            self.data if data is None else data, "group", self.marker, 9606, self.root,
            gene_activity=self.data, maximum_levels=1, review=review,
        )

    def test_replay(self):
        baseline = self.run_initial()
        options = dict(sample_key="sample", match_on="qc", use_counts=True, n_neighbors=1)
        current = self.run_initial(options)
        pd.testing.assert_frame_equal(baseline.obs, current.obs[baseline.obs.columns])
        self.assertNotIn("cell_type_report", baseline.obs)
        self.assertTrue((self.root / "marker_support.png").is_file())
        summary = pd.read_csv(self.root / "annotation_review.csv", dtype={"branch_id":str}, keep_default_na=False)
        self.assertEqual(summary.n_compared.tolist(), [1, 2, 0])
        self.assertEqual(summary.candidate.tolist(), ["A", "B", ""])
        self.assertEqual(summary.contrast_top.tolist(), ["A", "B", ""])
        tree = json.loads((self.root / "hierarchy.json").read_text())
        scores = json.loads((self.root / "annotations.json").read_text())
        replay = review_annotation(current[::-1], tree, scores, self.data[::-1], self.root, **options)
        np.testing.assert_allclose(summary.first_score[:2].astype(float), replay.first_score[:2])
        np.testing.assert_allclose(summary.candidate_delta[:2].astype(float), replay.candidate_delta[:2])
        with self.assertRaises(ValueError):
            review_annotation(current, tree, scores, self.data[:, ::-1], self.root)
        with self.assertRaises(ValueError):
            review_annotation(current[1:], tree, scores, self.data, self.root)
        tree["branches"][0]["residual_positions"] = [2, 3]
        with self.assertRaises(ValueError):
            review_annotation(current, tree, scores, self.data, self.root)

    def test_report_and_reopen(self):
        x = self.run_initial({})
        decision = dict(reason="ambiguous", evidence="markers", status="unresolved", alternative="B")
        y = report_annotation(x[::-1], {"1": decision})
        self.assertEqual(y.obs.cell_type_report.tolist(), ["Unresolved","Candidate: B","Candidate: B",
                                                          "Unresolved","Unresolved"])
        self.assertEqual(x.obs.cell_type_report.iloc[0], "Candidate: A")
        y.write_h5ad(self.root / "report.h5ad")
        z = report_annotation(ad.read_h5ad(self.root / "report.h5ad"),
                              {"2":dict(status="broad", cl_id="p", reason="shared", evidence="projection")}, self.marker)
        self.assertEqual(z.obs.cell_type_report.tolist()[1:3], ["Parent", "Parent"])
        self.assertEqual(z.uns["annotation_review"].at["1", "alternative"], "B")
        pd.testing.assert_series_equal(z.obs.cell_type_final, x.obs.cell_type_final[::-1])
        z.write_h5ad(self.root / "again.h5ad")
        confirmed = report_annotation(z, {"2":dict(status="supported", reason="resolved", evidence="panel")})
        self.assertEqual(confirmed.obs.cell_type_report.iloc[1], "B")
        self.assertNotIn("cell_type_report", self.run_initial(data=confirmed).obs)
        self.assertNotIn("annotation_review", self.data.uns)

    def test_invalid_decisions(self):
        x = self.run_initial()
        valid = dict(status="supported", reason="consistent", evidence="summary")
        for changes in [{"1":dict(valid, status="broad", cl_id="b")}, {"4":valid}, {"3":valid},
                        {"2":dict(valid, status="B")}, {"1":dict(valid, evidence="")}]:
            with self.assertRaises(ValueError):
                report_annotation(x, changes, self.marker)

    def test_matched_features(self):
        self.data.obs["qc"] = [1, 2, 3, 8, 9]
        for matrix in (self.data.X.toarray(), self.data.X):
            x = ad.AnnData(matrix, obs=self.data.obs, var=self.data.var)
            df = compare_features(x, "group", "g", match_on=x.obs.qc[::-1], n_neighbors=1)
            self.assertEqual(df.n_pool.tolist(), [3, 3])
            self.assertEqual(df.n_reference.tolist(), [1, 1])
            np.testing.assert_allclose(df.rank_gap_before, 0.5)
            np.testing.assert_allclose(df.rank_gap_after, 0.3)
            np.testing.assert_allclose(df.delta_mean, [7.5, -8])
            np.testing.assert_allclose(df.delta_fraction, [1,0])
            q = compare_features(x, "group", "g", strata="sample", match_on="qc", target_sum=100)
            self.assertTrue(q.loc[q.by_sample != "s", "delta_mean"].isna().all())
            np.testing.assert_array_equal(x.to_df(), self.data.to_df())
            with self.assertRaises(ValueError):
                compare_features(x, "group", "g", match_on="qc", n_neighbors=0)

    def test_pooled_matches_full_pool(self):
        self.run_initial({"plot":False})
        pooled = pd.read_csv(self.root / "annotation_review.csv")
        self.run_initial({"match_on":"qc", "n_neighbors":5, "plot":False})
        full = pd.read_csv(self.root / "annotation_review.csv")
        np.testing.assert_allclose(pooled.candidate_delta, full.candidate_delta, equal_nan=True)
        self.assertTrue(pooled.largest_sample_fraction.isna().all())

    def test_empty_pool(self):
        self.data.obs["group"] = "one"
        x = self.run_initial(dict(match_on="qc", plot=False))
        df = pd.read_csv(self.root / "annotation_review.csv")
        self.assertEqual(df.n_compared.tolist(), [0])
        self.assertTrue(df.contrast_top.isna().all())
        self.assertTrue(compare_features(x, "group", "one").delta_mean.isna().all())

    def test_execution_outputs(self):
        name = "science.annotation.annotate_scATAC_cell_types"
        self.tools[name] = tools()[name]
        catalog.insert_tools(self.db, [self.tools[name]])
        self.data.write_h5ad(self.directory / "cells.h5ad")
        data = objects.create_object(self.db, self.cid, "cells", type="AnnData", format="h5ad",
                                     path="cells.h5ad")
        ref = {"ref": data["id"]}
        self.add(name, adata=ref, groupby="group", marker_reference=str(self.marker), species=9606,
                 gene_activity=ref, maximum_levels=1, review={"sample_key":"sample","match_on":["qc"]})
        plan = operations.list_operations(self.db, self.task)
        rows = self.run_plan(plan)
        self.assertEqual(plan[0]["status"], "completed", plan[0].get("error"))
        files = {Path(row["path"]).name: row for row in rows}
        self.assertTrue({"annotation_review.csv", "annotation_samples.csv", "marker_support.png",
                         "annotated.h5ad", "annotations.json"} <= files.keys())
        context = dict(objects={r["id"]:r for r in rows}, resources={}, loaded={})
        key = files["annotation_review.csv"]["id"]
        values = table_contents(self.root, self.chat, context, [key])
        self.assertIn("contrast_top", values[key]["preview_csv"])

    def test_new_activity_inherits_observations(self):
        bare = self.data[::-1].copy()
        bare.obs = pd.DataFrame(index=bare.obs_names)
        with patch("science.annotation.iterative._gene_activity", return_value=(bare, {})):
            annotate_scATAC_cell_types(self.data, "group", self.marker, 9606, self.root, maximum_levels=1)
        activity = ad.read_h5ad(self.root / "completed/gene_activity.h5ad")
        self.assertTrue(activity.obs_names.equals(self.data.obs_names))
        np.testing.assert_array_equal(activity.X.toarray(), self.data.X.toarray())
        np.testing.assert_array_equal(activity.obs.qc, self.data.obs.qc)
        self.assertEqual(list(bare.obs), [])
        with self.assertRaisesRegex(KeyError, "Series"):
            compare_features(bare, self.data.obs.group, "g", match_on="qc")
        external = compare_features(bare, self.data.obs.group, "g", strata=self.data.obs["sample"],
                                    match_on=[self.data.obs.qc], aggregate=True)
        own = compare_features(activity, "group", "g", strata="sample", match_on="qc", aggregate=True)
        pd.testing.assert_frame_equal(own, external)
        self.assertEqual(own.n_compared.tolist(), [1, 1])

    def test_aggregate_weights_and_missing_controls(self):
        x = ad.AnnData(csr_matrix([[3], [5], [2], [0], [4], [99]]))
        x.obs["group"] = list("gghghg")
        x.obs["s"] = list("aaabbc")
        for match in (None, pd.Series(range(6), index=x.obs_names)):
            df = compare_features(x, "group", "g", strata="s", match_on=match, aggregate=True)
            row = df.iloc[0]
            self.assertEqual((row.n_group, row.n_compared, row.n_reference), (4, 3, 2))
            self.assertEqual((row.comparable_strata, row.positive_strata), (2, 1))
            self.assertAlmostEqual(row.mean_group, 8/3)
            self.assertAlmostEqual(row.delta_mean, 0)
            self.assertAlmostEqual(row.delta_fraction, -1/3)
        no_ref = compare_features(x[:2], "group", "g", aggregate=True)
        self.assertTrue(no_ref.delta_mean.isna().all())

    def test_support_on_final_members(self):
        x = self.run_initial(dict(sample_key="sample", match_on="qc", plot=False))
        tree = json.loads((self.root / "hierarchy.json").read_text())
        scores = json.loads((self.root / "annotations.json").read_text())
        table = pd.read_csv(self.root / "annotation_review.csv")
        result = inspect_annotation(tree, "support", 1, scores, gene_activity=self.data[::-1],
                                    adata=x[::-1], candidate=["1","2"], reference=["2"])
        self.assertEqual(result.candidate.tolist(), ["1","2"])
        self.assertEqual(result.n_compared.tolist(), [1,1])
        self.assertAlmostEqual(result.iloc[0].contribution, table.first_score[0])
        self.assertAlmostEqual(result.iloc[0].contrast_contribution, table.candidate_delta[0])
        self.assertEqual(result.iloc[0].positive_share, table.top_positive_share[0])
        self.assertEqual(table.first_strata[0], 1)
        self.assertEqual(result.member_rank.tolist(), [1,2])
        self.assertTrue(np.isnan(result.iloc[0].drop_rank))
        self.assertEqual(result.iloc[0].dropped_feature, "X")
        with self.assertRaises(ValueError):
            inspect_annotation(tree, "support", 1, scores, gene_activity=self.data, adata=x, reference="1")

    def test_shared_feature_removed_from_all_signatures(self):
        coeff = csr_matrix([[.6, .8, 1], [.8, 0, 0], [0, .6, 0]])
        means = np.array([12, 2, 2])
        ranks, leaders = _drop_feature(means, coeff, 0, ["a","b","c"], means @ coeff, np.ones(3))
        self.assertEqual(ranks.tolist(), [1,1,0])
        self.assertEqual(leaders, ["a","b"])

    def test_saved_names_and_shared_top_marker(self):
        with sqlite3.connect(self.marker) as db:
            db.execute("INSERT INTO cell_types VALUES ('3','C','a','equivalent')")
            db.execute("INSERT INTO marker_support VALUES ('NCBITaxon:9606','ALL','3','x',2,1)")
        x = self.run_initial(dict(plot=False))
        tree = json.loads((self.root / "hierarchy.json").read_text())
        scores = json.loads((self.root / "annotations.json").read_text())
        first = scores["initial"]["clusters"][0]
        first["ranking"].append(["other", 6, -1.])
        scores["initial"]["projection"]["candidate_names"]["other"] = "Other"
        ranking = inspect_annotation(tree, "ranking", 1, scores)
        self.assertEqual(ranking.cell_type.iloc[-1], "Other")
        with patch("science.annotation.review._drop_feature", wraps=_drop_feature) as drop:
            result = inspect_annotation(tree, "support", 1, scores, gene_activity=self.data,
                                        adata=x, candidate=["1","3"])
            drop.assert_called_once()
        self.assertEqual(result.dropped_feature.tolist(), ["X","X"])

    def test_report_concepts_and_sources(self):
        x = self.run_initial()
        x.obs["cell_ontology_id"] = ["a","a","a","a",None]
        x.obs["cell_ontology_mapping"] = ["equivalent"]*2 + ["broader"]*2 + [None]
        decision = dict(status="supported", reason="shared", evidence=[{"id":"obj","title":"marker table"}])
        y = report_annotation(x, {"1":decision, "2":decision})
        self.assertEqual(y.obs.cell_type_report_id.tolist(), ["a","a","2","2",""])
        self.assertEqual(y.uns["annotation_review"].at["1","evidence"], "marker table")
        y.write_h5ad(self.root / "review.h5ad")
        y = ad.read_h5ad(self.root / "review.h5ad")
        z = report_annotation(y[::-1], {"2":dict(decision, status="broad", cl_id="a", evidence="review")},
                              self.marker)
        self.assertEqual(z.obs.cell_type_report_id.tolist(), ["","a","a","a","a"])
        self.assertEqual(z.obs.cell_type_report.tolist(), ["Unresolved","A","A","A","A"])
        self.assertEqual(z.uns["annotation_evidence"].values.tolist(), [["1","obj","marker table"]])
        self.assertEqual(z.uns["annotation_review"].at["2","candidate"], "B")
        z.write_h5ad(self.root / "again.h5ad")
        self.assertNotIn("annotation_evidence", self.run_initial(data=z).uns)

    def test_batch_support_matches_separate_requests(self):
        x = self.run_initial(dict(plot=False, sample_key="sample", match_on=["qc"]))
        tree = json.loads((self.root / "hierarchy.json").read_text())
        scores = json.loads((self.root / "annotations.json").read_text())

        def support(branch, candidate):
            return inspect_annotation(tree, "support", branch, scores, adata=x,
                                      gene_activity=self.data, candidate=candidate)

        from science.annotation.review import _replay
        for candidate in (None, ["1", "2"]):
            with patch("science.annotation.review._replay", wraps=_replay) as replay:
                both = support([1, 2], candidate)
                replay.assert_called_once()
            singles = pd.concat([support(1, candidate), support(2, candidate)], ignore_index=True)
            pd.testing.assert_frame_equal(both, singles)

    def test_revised_roundtrip_and_batch_errors(self):
        x = self.run_initial({})
        with sqlite3.connect(self.marker) as db:
            db.execute("ALTER TABLE cell_types ADD COLUMN release_status TEXT DEFAULT 'included'")
            db.execute("INSERT INTO cell_types VALUES ('3','Subtype','b','broader','included')")
        d = dict(status="revised", agcell_id="2", reason="B vs A", evidence=[dict(id="obj", title="A vs B")])
        y = report_annotation(x, {"1": d}, self.marker)
        self.assertEqual(y.obs.cell_type_report_id.iloc[0], "b")
        self.assertEqual(y.obs.cell_type_report.iloc[0], "B")
        self.assertEqual(y.obs.cell_type_final.iloc[0], "A")
        self.assertEqual(x.obs.annotation_review_status.iloc[0], "candidate")
        y.write_h5ad(self.root / "new.h5ad")
        z = report_annotation(ad.read_h5ad(self.root / "new.h5ad"),
                              {"2": dict(d, agcell_id="3")}, self.marker)
        self.assertEqual(z.obs.cell_type_report_id.tolist(), ["b", "b", "3", "3", ""])
        self.assertEqual(z.uns["annotation_evidence"].branch_id.tolist(), ["1", "2"])
        self.assertEqual(z.uns["annotation_review"].at["1", "status"], "revised")
        w = report_annotation(z, {"1": dict(d, status="unresolved", evidence="weak")})
        self.assertEqual(w.obs.cell_type_report_id.iloc[0], "")
        self.assertEqual(w.uns["annotation_evidence"].branch_id.tolist(), ["2"])
        bad = {"1": dict(d, agcell_id=None, status="broad", cl_id="b"),
               "2": dict(d, agcell_id=None, status="broad", cl_id="a")}
        with self.assertRaises(ValueError) as error:
            report_annotation(x, bad, self.marker)
        for branch in ("分支 1", "分支 2", "ancestors"):
            self.assertIn(branch, str(error.exception))
        for invalid in (dict(d, evidence="text"), dict(d, agcell_id="unknown"), dict(d, agcell_id="1"),
                        dict(d, agcell_id=None, cl_id="p"), dict(d, evidence=[])):
            with self.assertRaises(ValueError):
                report_annotation(x, {"1": invalid}, self.marker)

    def test_evidence_id_binding(self):
        tool = "science.annotation.review.report_annotation"
        self.tools[tool] = tools()[tool]
        catalog.insert_tools(self.db, [self.tools[tool]])
        data = self.run_initial({})
        data.write_h5ad(self.directory / "ann.h5ad")
        obj = objects.create_object(self.db, self.cid, "ann", type="AnnData", format="h5ad", path="ann.h5ad")
        proof = objects.create_object(self.db, self.cid, "proof", type="table", format="csv", path="unused.csv")
        d = dict(status="revised", cl_id="b", reason="A vs B",
                 evidence=[dict(id={"ref": proof["id"], "field": "$id"}, title="comparison")])
        self.add(tool, adata={"ref":obj["id"]}, decisions={"1":d}, marker_reference=str(self.marker))
        plan = operations.list_operations(self.db, self.task)
        rows = self.run_plan(plan)
        self.assertEqual(plan[0]["status"], "completed", plan[0].get("error"))
        y = ad.read_h5ad(self.directory / rows[0]["path"])
        self.assertEqual(y.uns["annotation_evidence"].object_id.tolist(), [proof["id"]])

    def test_leave_one_out_uses_only_comparable_members(self):
        # 两个有效层各去掉一层，剩下的应与另一层的单独排名一致。
        x = self.data
        x.obs["sample"] = ["s", "t", "s", "t", "u"]
        x.obs["group"] = ["g", "g", "h", "h", "g"]
        x.X = csr_matrix([[8, 1], [3, 5], [0, 9], [3, 2], [8, 1]])
        self.run_initial(dict(plot=False, sample_key="sample"), data=x)
        rows = pd.read_csv(self.root / "annotation_samples.csv")
        stats = pd.read_csv(self.root / "annotation_review.csv")
        for bid, frame in rows.groupby("branch_id"):
            part = frame.set_index("sample")
            self.assertNotEqual(part.at["s", "contrast_top"], part.at["t", "contrast_top"])
            for key, other in [("s", "t"), ("t", "s")]:
                self.assertEqual(part.at[key, "remaining_cells"], 1)
                self.assertEqual(part.at[key, "without_sample_top"], part.at[other, "contrast_top"])
                self.assertEqual(part.at[key, "without_sample_rank"], part.at[other, "candidate_rank"])
            summary = stats.set_index("branch_id").loc[bid]
            self.assertEqual(summary.comparable_strata, 2)
            self.assertEqual(summary.leave_one_out_changes,
                             part.without_sample_top.dropna().ne(summary.contrast_top).sum())
        self.assertTrue(rows.loc[rows["sample"] == "u", "without_sample_top"].isna().all())

    def test_no_leave_out_with_one_sample(self):
        self.run_initial(dict(plot=False, sample_key="sample"))
        table = pd.read_csv(self.root / "annotation_review.csv")
        self.assertTrue(table.leave_one_out_changes.isna().all())
        self.assertEqual(table.largest_sample.iloc[1], "s")
        self.assertEqual(table.largest_sample_top.iloc[1], "B")

    def test_shared_evidence_binding(self):
        tool = "science.annotation.review.report_annotation"
        self.tools[tool] = tools()[tool]
        catalog.insert_tools(self.db, [self.tools[tool]])
        x = self.run_initial({})
        x.write_h5ad(self.directory / "ann.h5ad")
        obj = objects.create_object(self.db, self.cid, "ann", type="AnnData", format="h5ad", path="ann.h5ad")
        proof = objects.create_object(self.db, self.cid, "proof", type="table", format="csv", path="unused.csv")
        items = {"1": dict(reason="supported", status="supported", evidence=["分层对照"]),
                 "2": dict(reason="competing", status="unresolved", evidence="分层对照",
                           alternative="B", conflict="sample")}
        self.add(tool, adata={"ref":obj["id"]}, decisions=items,
                 evidence_sources={"分层对照":{"ref":proof["id"],"field":"$id"}})
        plan = operations.list_operations(self.db, self.task)
        rows = self.run_plan(plan)
        self.assertEqual(plan[0]["status"], "completed", plan[0].get("error"))
        y = ad.read_h5ad(self.directory / rows[0]["path"])
        links = y.uns["annotation_evidence"]
        self.assertEqual(links.object_id.tolist(), [proof["id"]]*2)
        self.assertEqual(links.title.tolist(), ["分层对照"]*2)
        self.assertEqual(y.uns["annotation_review"].at["2","alternative"], "B")
        self.assertEqual(y.obs.cell_type_report.iloc[2], "Unresolved")
        with self.assertRaisesRegex(ValueError, "未在 evidence_sources"):
            report_annotation(x, items, evidence_sources={"other":"obj"})

    def test_tool_catalog(self):
        for name in ("science.annotation.review.review_annotation", "science.annotation.review.report_annotation",
                     "science.annotation.annotate_scATAC_cell_types", "science.data.features.compare_features",
                     "science.data.clustering.embedding_correlations"):
            tool = tools()[name]
            described = describe_function(tool)
            self.assertEqual(set(tool["parameters"]),set(described["parameters"]))
