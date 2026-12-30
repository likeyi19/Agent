"""Task execution against committed fixtures and independent observers."""

import re
import sqlite3
import unittest
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import anndata
import numpy as np
import pandas as pd
import scanpy as sc

from runtime import execute, inputs, output
from runtime_fixture import RuntimeFixture
from science.formats.readers import read_data
from storage import catalog, conversations, database, objects, operations, tasks
from storage.database import new_id


class ExecuteTest(RuntimeFixture, unittest.TestCase):
    @contextmanager
    def measure(self, plan):
        self.db.commit()
        statements = []
        connections = []
        open_db = database.sqlite3.connect
        self.calls = []

        def traced_connect(*args, **kwargs):
            db = open_db(*args, **kwargs)
            connections.append(db)
            db.set_trace_callback(lambda sql: statements.append(sql.strip()))
            return db

        def outside_transaction(function):
            def checked(*args, **kwargs):
                self.assertFalse(connections[0].in_transaction)
                return function(*args, **kwargs)
            return checked

        def observe(tool, parameters):
            index = len(self.calls)
            task = tasks.get_task(self.db, self.cid, self.task)
            rows = self.db.execute(
                "SELECT status, started_at, completed_at FROM operations "
                "WHERE task_id = ? ORDER BY position", (self.task,)
            ).fetchall()
            self.assertEqual(task["status"], "running")
            self.assertEqual([row["status"] for row in rows],
                             ["completed"] * index + ["running"] +
                             ["pending"] * (len(plan) - index - 1))
            self.assertIsNotNone(rows[index]["started_at"])
            self.assertIsNone(rows[index]["completed_at"])
            result = native(tool, parameters)
            self.assertFalse(any(path.is_file() for path in (self.directory / "outputs").rglob("*")))
            self.calls.append((parameters, result))
            return result

        native = execute.invoke
        with ExitStack() as stack:
            stack.enter_context(patch.object(database.sqlite3, "connect", traced_connect))
            stack.enter_context(patch.object(execute, "invoke", outside_transaction(observe)))
            stack.enter_context(patch.object(execute, "resolve_parameters",
                                             outside_transaction(execute.resolve_parameters)))
            self.reader = stack.enter_context(patch.object(
                inputs, "read_data", side_effect=outside_transaction(inputs.read_data)))
            self.h5ad = stack.enter_context(patch.object(anndata, "read_h5ad", wraps=anndata.read_h5ad))
            self.writer = stack.enter_context(patch.object(
                output, "write_data", side_effect=outside_transaction(output.write_data)))
            stack.enter_context(patch.object(operations, "decode_json", side_effect=AssertionError))
            encoded = stack.enter_context(patch.object(operations, "encode_json", wraps=operations.encode_json))
            yield
            # 只允许随完成状态写入一次执行信息，不重新编码操作参数。
            self.assertEqual([call.args[0] for call in encoded.call_args_list],
                             [op["execution"] for op in plan if op.get("execution")])

        self.assertEqual(len(connections), 1)
        self.assertEqual(len(self.calls), len(plan))
        self.selects = [sql for sql in statements if sql.startswith("SELECT")]
        updates = [sql for sql in statements if sql.startswith("UPDATE")]
        self.assertEqual(len(updates), 2 * len(plan) + 2)
        for sql in updates:
            self.assertIn("status =", sql)
            self.assertNotIn("parameters", sql)
            self.assertNotIn("RETURNING", sql)
        self.assertEqual(statements.count("COMMIT"), len(plan) + 2)
        self.assertEqual(statements[-1], "COMMIT")
        start = max(i for i, sql in enumerate(statements[:-1]) if sql == "COMMIT")
        final = statements[start + 1:]
        registered = objects.list_objects(self.db, self.cid, self.task)
        self.assertEqual(len(registered), self.writer.call_count)
        self.assertEqual(len(final), len(registered) + 3)
        self.assertEqual(final[0].strip(), "BEGIN")
        self.assertTrue(all(sql.startswith("INSERT INTO objects") for sql in final[1:-2]))
        self.assertIn("UPDATE tasks", final[-2])
        self.assertIn("'completed'", final[-2])
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task)["status"], "completed")
        rows = operations.list_operations(self.db, self.task)
        self.assertEqual([r["parameters"] for r in rows], [r["parameters"] for r in plan])
        for row, (_, result) in zip(rows, self.calls, strict=True):
            self.assertIs(self.loaded[row["id"]], result)
            self.assertEqual(row["status"], "completed")
            self.assertIsNone(row["error"])
            self.assertTrue(row["started_at"])
            self.assertTrue(row["completed_at"])
            self.assertLessEqual(row["started_at"], row["completed_at"])

    def test_cross_package_sparse_execution(self):
        import episcanpy as epi
        import snapatac2 as snap
        from scipy.sparse import csr_matrix

        db, directory = self.db, self.directory
        chat, task = self.chat, self.task
        path = directory / "uploads/counts.h5ad"
        expected = anndata.AnnData(csr_matrix([
            [2., 0., 1.], [0., 4., 0.], [3., 2., 1.], [0., 1., 2.],
        ]))
        expected.obs["group"] = ["a", "a", "b", "b"]
        expected.write_h5ad(path)
        source = objects.create_object(db, chat["id"], "data", type="AnnData",
                                       format="h5ad", path="uploads/counts.h5ad")
        message = conversations.append_message(db, self.cid, "user", "test", source["id"])
        tasks.add_task_messages(db, tasks.get_task(db, self.cid, task), message["id"])
        add = self.add
        cells = {"ref": source["id"]}
        binarize = add("episcanpy.pp.binarize", adata=cells)
        normalize = add("scanpy.pp.normalize_total", adata=cells, target_sum=12)
        aggregate = add("snapatac2.tl.aggregate_X", adata=cells, groupby="group")
        log = add("scanpy.pp.log1p", data={"ref": aggregate})
        stats = add("scanpy.pp.normalize_total", adata=cells, target_sum=6, inplace=False)
        indices = add("numpy.nonzero", a={"ref": stats, "key": "norm_factor"})
        total = add("numpy.sum", a={"ref": indices, "key": 0})

        self.tools = catalog.load_tools(db, [tool["id"] for tool in self.tools.values()])
        plan = operations.list_operations(db, task)
        original = deepcopy(plan)
        self.records[source["id"]] = objects.list_objects(db, self.cid)[0]
        snapshots = []
        native = epi.pp.binarize

        def capture(*args, **kwargs):
            result = native(*args, **kwargs)
            snapshots.append(args[0].X.toarray())
            return result

        def save(data, target):
            self.assertEqual(len(self.calls), 7)
            statuses = db.execute("SELECT status FROM operations WHERE task_id = ?", (task,))
            self.assertEqual([row[0] for row in statuses], ["completed"] * 7)
            self.assertEqual(tasks.get_task(db, self.cid, task)["status"], "running")
            self.assertEqual(objects.list_objects(db, self.cid, task), [])
            return write(data, target)

        write = output.write_data
        with patch.object(epi.pp, "binarize", autospec=True, side_effect=capture), \
                patch.object(output, "write_data", save), self.measure(plan):
            outputs = self.run_plan(plan)
        self.assertEqual(self.selects, [])
        self.assertEqual(self.writer.call_count, 6)
        self.reader.assert_called_once_with(path, "h5ad", "AnnData")
        self.h5ad.assert_called_once_with(path)
        loaded = self.loaded
        data = loaded[source["id"]]
        for index in (0, 1, 2, 4):
            self.assertIs(self.calls[index][0]["adata"], data)
        self.assertIs(self.calls[3][0]["data"], loaded[aggregate])
        self.assertIs(self.calls[5][0]["a"], loaded[stats]["norm_factor"])
        self.assertIs(self.calls[6][0]["a"], loaded[indices][0])
        for op, prior in zip(plan, original, strict=True):
            for field in ("id", "tool_id", "position", "parameters"):
                self.assertEqual(op[field], prior[field])
            self.assertEqual(op["status"], "completed")
        modified = {r["properties"]["source"][0]: r["properties"]["modified_by"]
                    for r in outputs if "modified_by" in r["properties"]}
        self.assertEqual(modified, {source["id"]: normalize, aggregate: log})
        self.assertEqual(loaded.keys(), {source["id"], *(op["id"] for op in plan)})
        for identifier in (binarize, normalize, log):
            self.assertIsNone(loaded[identifier])

        epi.pp.binarize(expected)
        self.assertEqual(len(snapshots), 1)
        np.testing.assert_array_equal(snapshots[0], expected.X.toarray())
        sc.pp.normalize_total(expected, target_sum=12)
        direct = snap.tl.aggregate_X(expected, groupby="group")
        sc.pp.log1p(direct)
        factors = sc.pp.normalize_total(expected, target_sum=6, inplace=False)
        result = loaded[aggregate]
        self.assertIsNot(result, data)
        np.testing.assert_allclose(data.X.toarray(), expected.X.toarray())
        pd.testing.assert_index_equal(result.obs_names, direct.obs_names)
        pd.testing.assert_index_equal(result.var_names, direct.var_names)
        np.testing.assert_allclose(result.X, direct.X)
        np.testing.assert_allclose(loaded[stats]["X"].toarray(), factors["X"].toarray())
        np.testing.assert_allclose(loaded[stats]["norm_factor"], factors["norm_factor"])
        self.assertIsInstance(loaded[indices], tuple)
        expected_indices = np.nonzero(factors["norm_factor"])
        np.testing.assert_array_equal(loaded[indices][0], expected_indices[0])
        self.assertEqual(loaded[total], np.sum(expected_indices[0]))
        self.assertIsInstance(loaded[stats], dict)
        self.assertIsInstance(loaded[total], np.integer)
        results = {
            (source["id"],): ("AnnData", "h5ad", expected),
            (aggregate,): ("AnnData", "h5ad", direct),
            (stats, "X"): ("matrix", "npz", factors["X"]),
            (stats, "norm_factor"): ("vector", "npy", factors["norm_factor"]),
            (indices, 0): ("vector", "npy", expected_indices[0]),
            (total,): ("integer", "json", np.sum(expected_indices[0])),
        }
        self.assertEqual(len(outputs), 6)
        saved = objects.load_objects(db, self.cid, [row["id"] for row in outputs])
        self.assertEqual(saved, {row["id"]: row for row in outputs})
        self.assertEqual(len(objects.list_objects(db, self.cid, task)), 6)
        runs = set()
        for row in outputs:
            key = tuple(row["properties"]["source"])
            kind, fmt, reference = results.pop(key)
            self.assertEqual((row["conversation_id"], row["task_id"]), (self.cid, task))
            self.assertEqual((row["type"], row["format"]), (kind, fmt))
            relative = Path(row["path"])
            prefix, task_id, run, ref, filename = relative.parts
            self.assertEqual((prefix, task_id, ref), ("outputs", task, key[0]))
            self.assertTrue(filename.endswith("." + fmt))
            runs.add(run)
            actual = read_data(directory / relative, fmt, kind)
            if kind == "AnnData":
                pd.testing.assert_frame_equal(actual.obs, reference.obs, check_categorical=False)
                pd.testing.assert_frame_equal(actual.var, reference.var)
                self.assertEqual(actual.uns, reference.uns)
                if key[0] == aggregate:
                    np.testing.assert_allclose(actual.X, reference.X)
                else:
                    np.testing.assert_allclose(actual.X.toarray(), reference.X.toarray())
            elif kind == "matrix":
                np.testing.assert_allclose(actual.toarray(), reference.toarray())
            else:
                np.testing.assert_array_equal(actual, reference)
        self.assertEqual(len(runs), 1)
        self.assertEqual({p for p in (directory / "outputs").rglob("*") if p.is_file()},
                         {directory / row["path"] for row in outputs})
        for ref in (binarize, normalize, log):
            self.assertFalse((directory / "outputs" / task / run / ref).exists())

    def test_complete_metadata(self):
        source = objects.create_object(self.db, self.cid, "data", content=[1, 2])
        self.records[source["id"]] = source
        resource = self.resource("values.npy")
        self.resources = catalog.load_resources(self.db, resource)
        self.add("numpy.sum", a={"ref": source["id"]})
        self.add("numpy.sum", a={"ref": resource})
        self.tools = catalog.load_tools(self.db, self.tools["numpy.sum"]["id"])
        plan = operations.list_operations(self.db, self.task)
        with self.measure(plan):
            outputs = self.run_plan(plan)
        self.assertCountEqual([r["properties"]["source"] for r in outputs],
                              [[op["id"]] for op in plan])
        self.assertEqual(self.selects, [])
        self.assertEqual(self.reader.call_count, 1)

    def resource(self, path):
        directory = self.root / "resources"
        directory.mkdir(exist_ok=True)
        np.save(directory / path, np.array([1, 2]))
        identifier = new_id()
        catalog.insert_resources(self.db, [{
            "id": identifier, "type": "array", "format": "npy", "path": path,
            "summary": path, "properties": {}, "source": {},
        }])
        return identifier

    def test_partial_metadata_batched(self):
        first, second = [objects.create_object(self.db, self.cid, "data", content=[1, 2])["id"]
                         for _ in range(2)]
        a, b = self.resource("a.npy"), self.resource("b.npy")
        self.records[first] = {"id": first}
        self.resources[a] = {"id": a}
        self.add("numpy.sum", a={"ref": first})
        self.add("numpy.mean", a={"ref": second})
        self.add("numpy.mean", a={"ref": a})
        self.add("numpy.max", a={"ref": b})
        self.add("numpy.max", a={"ref": b})
        complete = self.tools["numpy.sum"]
        partial = self.tools["numpy.mean"]["id"]
        missing = self.tools["numpy.max"]["id"]
        self.tools = {complete["id"]: complete, partial: {"id": partial}}
        plan = operations.list_operations(self.db, self.task)
        with self.measure(plan):
            outputs = self.run_plan(plan)
        self.assertCountEqual([r["properties"]["source"] for r in outputs],
                              [[op["id"]] for op in plan])
        self.assertEqual(len(self.selects), 3)
        for sql, (table, ids) in zip(self.selects, [
            ("tools", [partial, missing]),
            ("objects", [self.cid, first, second, b]),
            ("resources", [a, b]),
        ]):
            self.assertIn("FROM " + table, sql)
            self.assertCountEqual(re.findall(r"'([^']+)'", sql), ids)
        self.assertEqual(self.reader.call_count, 2)
        self.assertIs(self.calls[3][0]["a"], self.calls[4][0]["a"])

    def test_preparation_failure(self):
        self.add("numpy.sum", a={"ref": new_id()})
        plan = operations.list_operations(self.db, self.task)
        failure = OSError("metadata unavailable")
        with patch.object(inputs, "load_objects", side_effect=failure), \
                patch.object(execute, "invoke") as invoke:
            with self.assertRaises(OSError) as caught:
                self.run_plan(plan)
        self.assertIs(caught.exception, failure)
        invoke.assert_not_called()
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task)["status"], "failed")
        self.assertEqual(operations.list_operations(self.db, self.task), plan)

    def test_resolution_failure(self):
        self.check_failure(native=False)

    def test_native_failure(self):
        self.check_failure(native=True)

    def check_failure(self, *, native):
        checkpoint = objects.create_object(self.db, self.cid, "checkpoint",
                                           task_id=self.task, content=[2, 3])
        first = self.add("numpy.sum", a={"ref": checkpoint["id"]})
        value = {"ref": first} if native else {"ref": first, "field": "missing"}
        if native:
            name = "episcanpy.pl.histogram"
            second = self.add(name, adata=value, key="score", save=True)
        else:
            second = self.add("numpy.mean", a=value)
        third = self.add("numpy.max", a={"ref": first})
        plan = operations.list_operations(self.db, self.task)
        previous = object()
        self.loaded["previous"] = previous
        failure = TypeError("inside native body")

        def interrupt(**kwargs):
            Path(kwargs["save"]).write_bytes(b"incomplete")
            raise failure

        with patch("episcanpy.pl.histogram", side_effect=interrupt) as failing, \
                patch.object(execute, "invoke", wraps=execute.invoke) as invoke:
            with self.assertRaises(TypeError if native else AttributeError) as caught:
                self.run_plan(plan)
        if native:
            failing.assert_called_once()
            self.assertIs(caught.exception, failure)
            proposed = Path(failing.call_args.kwargs["save"])
            self.assertTrue(proposed.is_absolute())
            self.assertEqual(proposed.name, "figure.png")
            self.assertIs(plan[1]["parameters"]["save"], True)
        else:
            failing.assert_not_called()
            self.assertIn("missing", str(caught.exception))
        self.assertEqual(invoke.call_count, 2 if native else 1)
        self.assertIs(self.loaded["previous"], previous)
        self.assertEqual(self.loaded[first], 5)
        self.assertNotIn(second, self.loaded)
        self.assertNotIn(third, self.loaded)
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task)["status"], "failed")
        done, failed, pending = operations.list_operations(self.db, self.task)
        self.assertEqual(done["status"], "completed")
        self.assertIsNone(done["error"])
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["parameters"], plan[1]["parameters"])
        self.assertTrue(failed["started_at"])
        self.assertTrue(failed["completed_at"])
        error = caught.exception
        self.assertEqual(failed["error"], f"{type(error).__name__}: {error}")
        self.assertEqual(pending, plan[2])
        self.assertEqual([op["status"] for op in plan], ["completed", "failed", "pending"])
        saved = objects.list_objects(self.db, self.cid, self.task)
        self.assertCountEqual([r["id"] for r in saved if r["path"] is None], [checkpoint["id"]])
        result, = [r for r in saved if r["path"]]
        self.assertEqual(result["properties"]["source"], [first])
        self.assertEqual((self.directory / result["path"]).read_text(), "5")
        self.assertEqual(objects.load_objects(self.db, self.cid, checkpoint["id"]),
                         {checkpoint["id"]: checkpoint})

    def test_missing_and_wrong_scope(self):
        self.add("numpy.sum", a=[1, 2])
        plan = operations.list_operations(self.db, self.task)
        other = conversations.create_conversation(self.db, self.root, self.chat["user_id"], "other")
        with patch.object(execute, "invoke") as invoke:
            for task, chat in [(new_id(), self.chat), (self.task, other)]:
                with self.assertRaisesRegex(LookupError, "Task not found"):
                    self.run_plan(plan, task, chat)
            self.assertEqual(tasks.get_task(self.db, self.cid, self.task)["status"], "pending")
            for operation in [dict(plan[0], id=new_id()), plan[0]]:
                task = tasks.create_task(self.db, self.cid)["id"]
                with self.assertRaisesRegex(LookupError, "Operation not found"):
                    self.run_plan([operation], task)
                self.assertEqual(tasks.get_task(self.db, self.cid, task)["status"], "failed")
            invoke.assert_not_called()
        self.assertEqual(operations.list_operations(self.db, self.task), plan)
        self.assertEqual(self.loaded, {})

    def test_reexecution_reuses_ids_and_cleans_only_unreferenced_files(self):
        vector = self.add("numpy.arange", stop=4)
        total = self.add("numpy.sum", a={"ref": vector})
        plan = operations.list_operations(self.db, self.task)
        old = self.run_plan(plan)
        by_source = {r["properties"]["source"][0]: r for r in old}
        retained = self.directory / by_source[vector]["path"]
        obsolete = self.directory / by_source[total]["path"]
        objects.create_object(self.db, self.cid, "alias", path=by_source[vector]["path"])
        old_memory = self.loaded
        self.loaded = {}
        statements = []
        connect = execute.connect
        update = execute.update_task
        cleanup = execute.unused_paths

        @contextmanager
        def trace(root):
            with connect(root) as db:
                db.set_trace_callback(lambda sql: statements.append(sql.strip()))
                yield db

        def before_commit(db, cid, task, status):
            if status == "completed":
                self.assertTrue(db.in_transaction)
                self.assertTrue(retained.exists() and obsolete.exists())
                self.assertEqual(objects.list_objects(self.db, cid, task),
                                 previous_overviews)
                self.assertEqual(tasks.get_task(self.db, cid, task)["status"], "running")
            return update(db, cid, task, status)

        def after_commit(db, cid, paths):
            self.assertFalse(db.in_transaction)
            self.assertEqual(tasks.get_task(self.db, cid, self.task)["status"], "completed")
            self.assertEqual(paths, {r["path"] for r in old})
            self.assertTrue(retained.exists() and obsolete.exists())
            return cleanup(db, cid, paths)

        previous_overviews = objects.list_objects(self.db, self.cid, self.task)
        with patch.object(execute, "connect", trace), \
                patch.object(execute, "update_task", before_commit), \
                patch.object(execute, "unused_paths", after_commit):
            fresh = self.run_plan(plan, previous=old)
        self.assertIsNot(old_memory[vector], self.loaded[vector])
        self.assertEqual(statements.count("COMMIT"), 4)
        self.assertEqual(sum(sql.startswith("UPDATE objects") for sql in statements), 2)
        self.assertEqual(sum(sql.startswith("SELECT") for sql in statements), 1)
        self.assertIn("json_each", statements[-1])
        self.assertTrue(retained.exists())
        self.assertFalse(obsolete.exists())
        self.assertEqual(len(fresh), 2)
        for record in fresh:
            original = by_source[record["properties"]["source"][0]]
            self.assertEqual(record["id"], original["id"])
            self.assertNotEqual(Path(record["path"]).parts[2], Path(original["path"]).parts[2])
            path = self.directory / record["path"]
            value = read_data(path, record["format"], record["type"])
            np.testing.assert_array_equal(value, self.loaded[record["properties"]["source"][0]])
        self.assertEqual(len(objects.list_objects(self.db, self.cid, self.task)), 2)
        other = tasks.create_task(self.db, self.cid)["id"]
        self.loaded = {}
        new_vector = operations.create_operation(self.db, other, plan[0]["tool_id"], plan[0]["parameters"])
        operations.create_operation(self.db, other, plan[1]["tool_id"], {"a": {"ref": new_vector["id"]}})
        independent = self.run_plan(operations.list_operations(self.db, other), other, previous=fresh)
        self.assertEqual(len(independent), 2)
        self.assertTrue(all(r["task_id"] == other for r in independent))
        self.assertTrue({r["id"] for r in fresh}.isdisjoint(r["id"] for r in independent))

    def test_save_failure_preserves_previous_outputs(self):
        self.check_output_failure(registration=False)

    def test_registration_failure_rolls_back_partial_updates(self):
        self.check_output_failure(registration=True)

    def check_output_failure(self, *, registration):
        vector = self.add("numpy.arange", stop=4)
        self.add("numpy.sum", a={"ref": vector})
        plan = operations.list_operations(self.db, self.task)
        previous = self.run_plan(plan)
        self.loaded = {}
        module = output
        name = "update_object" if registration else "write_data"
        actual = getattr(module, name)
        error = sqlite3.IntegrityError("registration") if registration else OSError("save")

        def fail_second(*args, **kwargs):
            if instrument.call_count == 2:
                raise error
            return actual(*args, **kwargs)

        with patch.object(module, name, side_effect=fail_second) as instrument:
            with self.assertRaises(type(error)) as caught:
                self.run_plan(plan, previous=previous)
        self.assertIs(caught.exception, error)
        self.assertEqual(instrument.call_count, 2)
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task)["status"], "failed")
        for row in operations.list_operations(self.db, self.task):
            self.assertEqual(row["status"], "completed")
            self.assertIsNone(row["error"])
        self.assertEqual(objects.load_objects(self.db, self.cid, [r["id"] for r in previous]),
                         {r["id"]: r for r in previous})
        self.assertEqual(len(objects.list_objects(self.db, self.cid, self.task)), 2)
        for row in previous:
            value = read_data(self.directory / row["path"], row["format"], row["type"])
            np.testing.assert_array_equal(value, self.loaded[row["properties"]["source"][0]])
