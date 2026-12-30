"""Check the read-only evidence interfaces without a production resource installation."""
import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anndata
import numpy as np
import pandas as pd

from agent.information import inspect_objects
from catalog import registered
from llm.session import content
from runtime.functions import describe_function
from science.annotation.evidence import inspect_annotation, query_markers, cell_type_relations


class Evidence(unittest.TestCase):
    def test_lookup(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "markers.sqlite"
        db = sqlite3.connect(path)
        db.executescript("""
        CREATE TABLE species(species_id, species_name);
        INSERT INTO species VALUES ('NCBITaxon:9606','Homo sapiens');
        CREATE TABLE tissues(tissue_id,tissue_name);
        INSERT INTO tissues VALUES ('t','lung');
        CREATE TABLE cl_terms(cl_id,cl_name);
        INSERT INTO cl_terms VALUES ('CL:1','parent'),('CL:2','child');
        CREATE TABLE cl_hierarchy(child_cl_id,parent_cl_id);
        INSERT INTO cl_hierarchy VALUES ('CL:2','CL:1');
        CREATE TABLE cell_types(cell_type_id,cell_type_name,cl_id,cl_relation,release_status);
        INSERT INTO cell_types VALUES ('c','target','CL:2','broader','included');
        CREATE TABLE genes(gene_id,gene_symbol);
        INSERT INTO genes VALUES ('g','GENE');
        CREATE TABLE marker_support(species_id,scope_key,cell_type_id,gene_id,record_count,reference_count);
        INSERT INTO marker_support VALUES ('NCBITaxon:9606','t','c','g',7,2);
        CREATE TABLE marker_evidence(species_id,cell_type_id,gene_id,evidence_id,tissue_id,original_tissue,
          original_uberon_id,original_cell_name,original_gene_name,marker_direction,source_database,source_table,
          source_row_1based,reference,source_attribution,pmid,publication_title,publication_year,technology,
          series_id,disease_category,disease,condition,disease_ontology_id,log2fc,p_value,adjusted_p_value,
          pct1,ecs_global,ecs_tissue_specific,sps_global,sps_tissue_specific);
        INSERT INTO marker_evidence(species_id,cell_type_id,gene_id,evidence_id,tissue_id,original_tissue,marker_direction)
          VALUES ('NCBITaxon:9606','c','g','explicit','t','Lung','negative'),
                 ('NCBITaxon:9606','c','g','general',NULL,NULL,'positive');
        """)
        db.close()
        self.assertEqual(query_markers(path, 9606, "lung", "CL:2", ["gene"]).reference_count.tolist(),[2])
        self.assertEqual(query_markers(path,9606,genes=pd.Series(["gene"]),tissue="lung").cell_type_id.tolist(),["c"])
        self.assertEqual(query_markers(path, 9606, "lung", evidence=True).shape[0],2)
        self.assertEqual(query_markers(path, 9606, "lung", evidence=True,
                          original_tissue="lung", direction="negative").evidence_id.tolist(),["explicit"])
        compact = cell_type_relations(path, "CL:1", concepts_only=True)
        self.assertEqual(compact.columns.tolist(), ["query_cl_id", "cl_id", "cl_name"])
        self.assertEqual(compact.cl_id.tolist(), ["CL:2"])
        self.assertEqual(cell_type_relations(path,"CL:1").cl_relation.tolist(),["broader"])
        self.assertEqual(cell_type_relations(path,"target","parents").cl_id.tolist(),["CL:1"])

        with sqlite3.connect(path) as db:
            db.execute("INSERT INTO cl_terms VALUES ('CL:3','sibling'),('CL:4','leaf')")
            db.execute("INSERT INTO cl_hierarchy VALUES ('CL:3','CL:1'),('CL:4','CL:2')")
            db.execute("INSERT INTO cell_types VALUES ('d','other','CL:2','equivalent','included')")
        self.assertEqual(cell_type_relations(path,"c","self").cell_type_id.tolist(), ["c"])
        self.assertEqual(len(cell_type_relations(path,"CL:2","self")), 2)
        result = cell_type_relations(path, "CL:4", "ancestors", True)
        self.assertEqual(result.path.tolist(), ["CL:4 → CL:2 → CL:1", "CL:4 → CL:2"])
        self.assertEqual(cell_type_relations(path, ["c","CL:4"], "common", True).cl_id.tolist(),
                         ["CL:2", "CL:2"])
        self.assertEqual(set(cell_type_relations(path, ["c","CL:3"], "common").cl_id), {"CL:1"})
        with self.assertRaises(ValueError):
            cell_type_relations(path, ["CL:3","bad"], "common")

    def test_region_compatibility(self):
        from science.atac.regions import check_region_bounds
        path = Path(self.enterContext(TemporaryDirectory()))
        a, b = path/"a", path/"b"
        a.write_text("chr1 10\nchr1_KI123v1_random 4\n")
        b.write_text("chr1 8\nKI123.2 8\n")
        regions = ["chr1:1-10", "KI123.1:1-3", "chr1:3-2"]
        result = check_region_bounds(regions, {"a":a, "b":b}, one_based=True)
        self.assertEqual(result.in_bounds.tolist(), [2,0])
        self.assertEqual(result.unknown_regions.tolist(), [0,1])
        self.assertEqual(result.invalid_regions.tolist(), [1,1])
        self.assertEqual(result.max_excess.tolist(), [0,2])

    def test_local_members_and_marker_alignment(self):
        tree = dict(cell_ids=["a","b","c"], branches=[dict(branch_id="1", positions=[2,0],
                    residual_positions=[0], cluster="0", annotation_round="initial")])
        split = {"1":{"children":[dict(cluster="3",local_positions=[0],retained=False)]}}
        members = inspect_annotation(tree,"members",1,subdivisions=split,local_cluster=3)
        self.assertEqual(members.cell_id.tolist(), ["c"])
        self.assertFalse(members.final_here.iloc[0])
        data = anndata.AnnData(np.array([[1.,0.],[0.,1.],[0.,1.]]))
        data.obs_names = ["c","b","a"]
        proj = dict(features=list(data.var_names), candidate_ids=["A"], candidate_columns=[0],
                    records=[[0,"g",1,1,["g"]]], candidate_norms=[1.])
        ann = {"initial":{"projection":proj},"1":{"clusters":[dict(cluster="3",n=1,decision={"leaders":["A"]})]}}
        frame = inspect_annotation(tree,"markers",1,ann,split,gene_activity=data,local_cluster=3)
        self.assertAlmostEqual(frame.contribution.iloc[0],2/np.sqrt(3))
        with self.assertRaises(ValueError):
            inspect_annotation(tree,"markers",1,ann,split,gene_activity=data[1:],local_cluster=3)

    def test_local_embedding_by_cell_id(self):
        import h5py
        from science.data import set_anndata_field, subset_anndata

        path = Path(self.enterContext(TemporaryDirectory())) / "local.h5"
        tree = dict(cell_ids=["001", "010", "z"], branches=[dict(branch_id="7", positions=[2, 0, 1])])
        x = np.arange(6, dtype=float).reshape(3, 2)
        with h5py.File(path, "w") as f:
            anndata.io.write_elem(f, "7", dict(X_spectral=x, labels=np.array(["3","1","3"], dtype=object)))
        def read(**kwargs):
            return inspect_annotation(tree, "embedding", 7, local_refinement=path, **kwargs)
        self.assertEqual(read().index.tolist(), ["z", "001", "010"])
        with h5py.File(path, "a") as f:
            anndata.io.write_elem(f["7"], "cell_ids", np.array(["z","001","010"], dtype=object))
        rep = read(local_cluster=3)
        a = anndata.AnnData(np.eye(3), obs=pd.DataFrame(index=tree["cell_ids"]))
        local = subset_anndata(a, obs=rep.index)
        set_anndata_field(local, "obsm", rep, "X_local")
        np.testing.assert_equal(local.obsm["X_local"].values, x[[0, 2]])
        self.assertNotIn("X_local", a.obsm)
        with self.assertRaises(ValueError):
            read(local_cluster=10)
        tree["cell_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "细胞 ID"):
            read()
        tree["branches"][0]["positions"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "不匹配"):
            read()
        tree["branches"][0]["branch_id"] = "8"
        with self.assertRaisesRegex(ValueError, "没有保存"):
            inspect_annotation(tree, "embedding", 8, local_refinement=path)

    def test_pair_evidence_uses_saved_decisions(self):
        h = dict(q3_threshold=.8, branches=[dict(branch_id="1", positions=[0,1])])
        pair = dict(x="a", y="b", x_original=dict(id="X", score=.5), y_original=dict(id="Y"),
                    x_direction=dict(support=.75, support_n=3), y_direction=dict(support=.9),
                    q3=.75, qualifies=False)
        split = {"1": dict(children=[], comparisons=[pair,dict(pair,x="c",q3=None,x_direction=None)])}
        r = inspect_annotation(h,"comparisons",1,subdivisions=split)
        self.assertEqual(r.threshold.tolist(),[.8,.8])
        self.assertTrue(pd.isna(r.loc[1,"x_support"]))
        self.assertFalse(r.qualifies.any())
        q = inspect_annotation(h,"comparisons",1,subdivisions=split,local_cluster="a")
        self.assertEqual(q.x_support_n.item(),3)

    def test_model_preview_does_not_open_large_file(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        with (folder/"large.json").open("wb") as f:
            f.truncate(17_507_591)
        objects = {"id":dict(id="id",path="large.json",format="json",type="path",properties={})}
        with patch("agent.information.conversation_dir",return_value=folder), patch("agent.information.describe") as read:
            info = inspect_objects(folder,{"id":"chat"},objects,["id"],{},content=True)
            read.assert_not_called()
        self.assertEqual(info["id"]["size_bytes"], 17_507_591)
        payload = json.loads(content({"outputs":[dict(objects["id"],content="x"*1_000_001)]},None))
        self.assertEqual(payload["outputs"][0]["id"],"id")
        self.assertIn("preview_omitted",payload["outputs"][0]["content"])

    def test_catalog(self):
        tools = [describe_function(t) for t in registered() if t["name"].startswith("science.annotation.evidence.")]
        self.assertEqual(len(tools),3)
        for tool in tools:
            self.assertTrue(all("description" in p for p in tool["parameters"].values()))
