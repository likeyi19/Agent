"""Output organization and registration within one execution directory."""

from asyncio import CancelledError
import unittest
from unittest.mock import patch

import anndata
import h5py
import numpy as np
import snapatac2 as snap

from runtime import output
from runtime_fixture import RuntimeFixture
from science.formats import readers
from storage import objects, operations
from storage.database import new_id


class OutputTest(RuntimeFixture, unittest.TestCase):
    def test_mixed_results_and_native_files(self):
        empty, plain, items, composite, native = [
            self.add(name) for name in ("empty", "plain", "items", "mixed", "native")
        ]
        self.tools["native"]["outputs"] = {"file": {"figure": {"type": "figure"}}}
        tools = {tool["id"]: tool for tool in self.tools.values()}
        plan = operations.list_operations(self.db, self.task)
        task_dir = self.directory / "outputs" / self.task
        old = task_dir / new_id() / native / "old.png"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old")
        run = task_dir / new_id()
        folder = run / native
        folder.mkdir(parents=True)
        for filename in ("chart.html", "nested/counts.tsv.gz", "sites.bed.gz"):
            path = folder / filename
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"native")
        backed = snap.AnnData(filename=folder / "cells.h5ad", X=np.eye(2))
        self.addCleanup(backed.close)
        matrix = np.eye(2)
        self.loaded.update({
            empty: None,
            plain: {"nested": [False, 0, None]},
            items: [1, 2, "x"],
            composite: {"data": [matrix, matrix, 0, 0]},
            native: backed,
        })
        cache = {}
        with patch.object(output, "write_data", wraps=output.write_data) as writer, \
                patch.object(output, "create_object", wraps=objects.create_object) as register, \
                patch.object(readers, "read_data", side_effect=AssertionError), \
                patch.object(anndata, "read_h5ad", side_effect=AssertionError), \
                patch.object(h5py, "File", side_effect=AssertionError), \
                patch.object(np, "load", side_effect=AssertionError):
            records, replaced = output.save_outputs(
                self.db, self.directory, run, self.cid, self.task, plan, tools, {}, {}, self.loaded,
                output_cache=cache,
            )
        self.assertEqual(replaced, set())
        self.assertEqual(writer.call_count, 5)
        self.assertEqual(register.call_count, 9)
        self.assertFalse((run / empty).exists())
        self.assertEqual(old.read_bytes(), b"old")
        expected = {
            (plain,): ("dict", "json", self.loaded[plain]),
            (items,): ("array", "json", self.loaded[items]),
            (composite, "data", 0): ("matrix", "npy", matrix),
            (composite, "data", 2): ("integer", "json", 0),
            (composite, "data", 3): ("integer", "json", 0),
            (native, "file", "chart.html"): ("figure", "html", None),
            (native, "file", "nested/counts.tsv.gz"): ("path", "tsv.gz", None),
            (native, "file", "sites.bed.gz"): ("path", "bed.gz", None),
            (native, "file", "cells.h5ad"): ("AnnData", "h5ad", None),
        }
        for record in records:
            source = tuple(record["properties"]["source"])
            kind, fmt, value = expected.pop(source)
            self.assertEqual((record["type"], record["format"]), (kind, fmt))
            path = self.directory / record["path"]
            self.assertTrue(path.is_relative_to(run / source[0]))
            if value is None:
                self.assertEqual(path, folder / source[-1])
            else:
                actual = readers.read_data(path, fmt, kind)
                if kind == "matrix":
                    np.testing.assert_array_equal(actual, value)
                else:
                    self.assertEqual(actual, value)
        self.assertFalse(expected)
        memory = {tuple(r["properties"]["source"]): cache[r["id"]]
                  for r in records if r["id"] in cache}
        self.assertEqual(set(memory), {(plain,), (items,), (composite, "data", 0),
                                       (composite, "data", 2), (composite, "data", 3)})
        self.assertIs(memory[composite, "data", 0], matrix)
        self.assertIs(memory[plain,], self.loaded[plain])
        self.assertEqual(objects.load_objects(self.db, self.cid, [r["id"] for r in records]),
                         {r["id"]: r for r in records})

    def test_native_training_cancel_preserves_last_observation(self):
        from science.models.history import History, directory, read_training, request_finish
        from web import native

        stage = self.root / "stage"
        stage.mkdir()

        def interrupt(*args, **kwargs):
            self.assertTrue((stage / "work").is_dir())
            self.assertTrue((stage / "objects").is_dir())
            history = History(directory(stage), {"steps": 10})
            history.publish(phase="training", executed_iterations=4, train={"loss": 0.25})
            request_finish(stage)
            self.assertTrue(history.finish_requested(4))
            raise CancelledError()

        with patch.object(native.subprocess, "run", side_effect=interrupt), self.assertRaises(CancelledError):
            native.call(dict(package="epiagent", inputs={}, outputs={}), {}, stage)
        summary = read_training(stage)["summary"]
        self.assertEqual(summary["phase"], "canceled")
        self.assertEqual(summary["executed_iterations"], 4)
        self.assertEqual(summary["train"], {"loss": 0.25})
        self.assertFalse((stage / "finish.request").exists())

    def test_late_finish_is_not_an_output(self):
        from science.models.history import History, directory, request_finish

        op = self.add("native")
        run = self.directory / "outputs" / self.task / new_id()
        stage = run / op
        history = History(directory(stage), {"steps": 3})
        history.publish(phase="completed", executed_iterations=3, completion_reason="completed")
        request_finish(stage)
        self.assertFalse(history.marker.exists())
        history.marker.touch()  # 模拟并发请求在收尾后才写入。
        (stage / "empty.txt").touch()
        records, _ = output.save_outputs(
            self.db, self.directory, run, self.cid, self.task,
            operations.list_operations(self.db, self.task), {t["id"]: t for t in self.tools.values()},
            {}, {}, {},
        )
        self.assertEqual({r["properties"]["source"][-1] for r in records},
                         {"completed/training.json", "completed/training_summary.json", "empty.txt"})

    def test_no_independent_output(self):
        operation = self.add("builtins.print", end="")
        self.assertEqual(self.run_plan(operations.list_operations(self.db, self.task)), [])
        self.assertIsNone(self.loaded[operation])
        self.assertFalse((self.directory / "outputs" / self.task).exists())
