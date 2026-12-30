"""表格在原生接口间直接传递，含保存后从旧任务续接的情形。"""

import unittest

import numpy as np
import pandas as pd
import polars as pl
import snapatac2 as snap

from catalog import tools
from runtime.inputs import make_input_resolver, resolve_parameters
from runtime.invoke import invoke
from runtime_fixture import RuntimeFixture
from science.atac.regions import intervals
from storage import catalog, objects, operations, tasks


class TableHandoff(RuntimeFixture, unittest.TestCase):
    def test_coordinates(self):
        frame = pl.DataFrame({"score": [3, 2, 3], "seq": ["chr2", "chr1", "chr2"],
                              "lo": [8, 1, 8], "hi": [9, 4, 9]})
        columns = ["seq", "lo", "hi"]
        names = ["chr2:7-9", "chr1:0-4", "chr2:7-9"]
        for table in (frame, frame.to_pandas()):
            result = intervals(table, columns, one_based=True)
            self.assertEqual(result.score.tolist(), [3, 2, 3])
            self.assertEqual(intervals(table, columns, True, as_strings=True), names)
            self.assertEqual(intervals(result, as_strings=True), names)
            self.assertEqual(list(table["lo"]), [8, 1, 8])
        self.assertEqual(intervals(pl.Series(names), as_strings=True), names)
        bed = self.root / "regions.bed"
        bed.write_text("chr1\t0\t4\ttag\n")
        self.assertEqual(intervals(bed).iloc[0].tolist(), ["chr1", 0, 4, "tag"])
        self.assertEqual(intervals(bed, as_strings=True), ["chr1:0-4"])

    def test_pandas_and_native_inputs(self):
        frame = pl.DataFrame({"id": ["001", "002"], "count": [2, 3]})
        self.loaded["a"] = frame
        resolve = make_input_resolver(self.root, self.directory, {}, {}, self.loaded, {})
        def call(name, **params):
            op = {"parameters": params}
            tool = tools()[name]
            return invoke(tool, resolve_parameters(op, tool, resolve, self.loaded))
        ref = {"ref": "a"}
        joined = call("pandas.concat", objs=[ref, ref], ignore_index=True)
        pd.testing.assert_frame_equal(joined, pd.concat([frame.to_pandas()]*2, ignore_index=True))
        col = call("operator.getitem", a=ref, b="id")
        self.assertIsInstance(col, pl.Series)
        self.assertIs(resolve("a"), frame)
        call("pandas.DataFrame.drop", self=ref, columns=["count"], inplace=True)
        self.assertEqual(resolve("a").columns.tolist(), ["id"])
        self.assertEqual(frame.columns, ["id", "count"])

    def test_coordinate_table_with_score_first(self):
        from science.data.targets import resolve_ccre_targets
        vocab = self.root / "targets.bed"
        vocab.write_text("chr1\t0\t9\nchr1\t10\t20\n")
        peaks = pl.DataFrame({"score": [4], "chrom": ["chr1"], "start": [10], "end": [13]})
        matches = resolve_ccre_targets(vocab, regions=peaks)
        self.assertEqual(matches.target.tolist(), ["chr1:10-20"])

    def test_saved_table_to_peak_matrix(self):
        self.peak_matrix(False)

    def test_backed_matrix_immediate_inspection(self):
        self.peak_matrix(True)

    def peak_matrix(self, backed):
        previous = tasks.create_task(self.db, self.cid, status="failed")["id"]
        fragments = self.root / "fragments.tsv"
        fragments.write_text("chr1\t10\t20\tC1\t1\nchr1\t30\t40\tC1\t1\nchr1\t80\t90\tC2\t1\n")
        cells = snap.pp.import_fragments(fragments, chrom_sizes={"chr1": 1000},
                                         min_num_fragments=1, n_jobs=1)
        cells.write_h5ad(self.directory / "cells.h5ad")
        pl.DataFrame({"chrom": ["chr1", "chr1"], "start": [75, 0], "end": [95, 60],
                      "score": [7, 4]}).write_parquet(self.directory / "peaks.parquet")

        def saved(name, kind, fmt):
            row = objects.create_object(self.db, self.cid, name, task_id=previous,
                                        path=name+"."+fmt, type=kind, format=fmt)
            return {"ref": row["id"]}

        regions = tools()["science.atac.regions.intervals"]
        matrix = tools()["snapatac2.pp.make_peak_matrix"]
        catalog.insert_tools(self.db, [regions, matrix])
        a = operations.create_operation(self.db, self.task, regions["id"], {
            "regions": saved("peaks", "table", "parquet"), "as_strings": True}, save=False)
        params = {"adata": saved("cells", "AnnData", "h5ad"), "use_rep": {"ref": a["id"]}}
        if backed:
            params["file"] = "matrix.h5ad"
        b = operations.create_operation(self.db, self.task, matrix["id"], params, save=not backed)
        outputs = self.run_plan([a, b])
        self.assertEqual([o["format"] for o in outputs], ["h5ad"])
        file = self.directory / outputs[0]["path"]
        folder = self.directory / "outputs" / self.task
        self.assertEqual([p for p in folder.rglob("*") if p.is_file()], [file])
        if backed:
            from agent.information import inspect_objects
            from unittest.mock import patch
            obj, = outputs
            key = obj["id"]
            by_id = {key: obj}
            # 强引用仍存在，文件锁必须已经释放。重复查阅不再打开文件。
            self.assertIsNotNone(self.loaded[b["id"]])
            inspect_objects(self.root, self.chat, by_id, [key], {}, content=True)
            self.assertEqual(by_id[key]["properties"]["matrices"]["X"]["shape"], [2, 2])
            with patch("science.formats.properties.read_properties") as read:
                inspect_objects(self.root, self.chat, by_id, [key], {}, content=True)
                read.assert_not_called()
            outputs = [by_id[key]]
        from science.formats.readers import read_data
        result = read_data(file, "h5ad", "AnnData")
        self.assertEqual(list(result.obs_names), ["C1", "C2"])
        self.assertEqual(list(result.var_names), ["chr1:75-95", "chr1:0-60"])
        np.testing.assert_array_equal(result.X.toarray(), [[0, 2], [1, 0]])
        props = outputs[0]["properties"]
        self.assertEqual(props["obs_index"]["examples"], list(result.obs_names))
        self.assertEqual(props["var_index"]["examples"], list(result.var_names))
        evidence = operations.get_operation(self.db, self.task, b["id"])["execution"]
        self.assertEqual(evidence["software"]["name"], "snapatac2")
        self.assertIn("counting_strategy", evidence["defaults"])
        self.assertNotIn("use_rep", evidence["defaults"])
