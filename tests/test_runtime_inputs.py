"""Runtime input tests with isolated storage and synthetic scientific files."""

import re
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import anndata
import numpy as np

from runtime import inputs
from storage import catalog, conversations, objects, users
from storage.database import connect, initialize, new_id


def ref(identifier):
    return {"ref": identifier}


class RuntimeInputsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        initialize(self.root)
        self.db = self.enterContext(connect(self.root))
        user = users.create_user(self.db, "researcher", "test-hash")
        chat = conversations.create_conversation(self.db, self.root, user["id"], "test")
        self.cid = chat["id"]
        self.directory = conversations.conversation_dir(self.root, chat)
        self.resources_dir = self.root / "resources"
        self.resources_dir.mkdir()
        self.loaded = {}
        self.reader = self.enterContext(patch.object(inputs, "read_data", wraps=inputs.read_data))

    def register(self, **fields):
        return objects.create_object(self.db, self.cid, "input", **fields)["id"]

    def resource(self, path):
        identifier = new_id()
        catalog.insert_resources(self.db, [{
            "id": identifier, "path": path, "type": "models", "format": Path(path).suffix[1:],
            "summary": "fixture", "properties": {}, "source": {},
        }])
        return identifier

    def cells(self):
        data = anndata.AnnData(np.array([[1.0], [2.0]]))
        data.obs["score"] = [3, 4]
        data.obsm["embedding"] = np.array([[5], [6]])
        data.write_h5ad(self.directory / "uploads/cells.h5ad")
        return self.register(type="AnnData", format="h5ad", path="uploads/cells.h5ad")

    def resolver(self, plan=None):
        records = {row["id"]: row for row in objects.list_objects(self.db, self.cid)}
        resources = {row["id"]: row for row in catalog.list_resources(self.db)}
        if plan is None:
            plan = [{"id": new_id(), "parameters": {"items": [ref(i) for i in records | resources]}}]
        inputs.prepare_inputs(self.db, self.cid, plan, records, resources)
        completed = {op["id"]: op for op in plan}
        return inputs.make_input_resolver(
            self.root, self.directory, records, resources, self.loaded, completed
        )

    def trace(self):
        statements = []
        self.db.set_trace_callback(statements.append)
        self.addCleanup(self.db.set_trace_callback, None)
        return statements

    def test_resolver_does_not_retain_results(self):
        import weakref
        value = np.arange(5)
        ref = weakref.ref(value)
        resolve = inputs.make_input_resolver(self.root, self.directory, {}, {}, {"tmp":value}, {})
        self.assertIs(resolve("tmp"), value)
        del value, resolve
        self.assertIsNone(ref())

    def test_complete_planning_records_need_no_queries_or_reads(self):
        source = self.cells()
        model = self.resource("model.npy")
        records = objects.load_objects(self.db, self.cid, source)
        resources = catalog.load_resources(self.db, model)
        plan = [{"id": new_id(), "parameters": {"data": ref(source), "model": ref(model)}}]
        statements = self.trace()
        for _ in range(2):
            inputs.prepare_inputs(self.db, self.cid, plan, records, resources)
        self.assertEqual(statements, [])
        self.reader.assert_not_called()

    def test_overviews_batch_only_missing_ids_and_follow_member_owner(self):
        owner = self.cells()
        member = self.register(content={"ref": owner, "field": "obs", "key": "score"})
        overview = self.register(content=False)
        known = self.register(content=0)
        absent = self.register(content=[1])
        unused = self.register()
        first = self.resource("first.npy")
        second = self.resource("second.json")
        ready = self.resource("ready.npy")
        unknown = self.resource("unknown.json")
        records = {row["id"]: row for row in objects.list_objects(self.db, self.cid)
                   if row["id"] in (owner, member, overview, unused)}
        records.update(objects.load_objects(self.db, self.cid, known))
        resources = {row["id"]: row for row in catalog.list_resources(self.db)
                     if row["id"] != unknown}
        resources.update(catalog.load_resources(self.db, ready))
        upstream = new_id()
        plan = [
            {"id": upstream, "parameters": {"nested": [ref(member), ref(overview), ref(first), ref(known)]}},
            {"id": new_id(), "parameters": {"items": [ref(first), ref(second), ref(ready), ref(absent),
                                      ref(unknown), ref(member), ref(overview), ref(upstream), {"ref": upstream, "key": 0},
                                      {"ref": upstream, "parameter": "output_file"}]}},
        ]
        statements = self.trace()
        inputs.prepare_inputs(self.db, self.cid, plan, records, resources)
        self.assertEqual(len(statements), 2)
        for sql, (table, ids) in zip(statements, [
            ("objects", [member, overview, absent, unknown]),
            ("resources", [first, second, unknown]),
        ]):
            self.assertIn("FROM " + table, sql)
            self.assertCountEqual(re.findall(r"'([^']+)'", sql), ids + ([self.cid] if table == "objects" else []))
        self.assertNotIn("content", records[unused])
        self.assertNotIn("content", records[owner])
        self.assertIs(records[overview]["content"], False)
        self.assertEqual(records[owner]["path"], "uploads/cells.h5ad")
        self.assertEqual(resources[unknown]["path"], "unknown.json")
        statements.clear()
        inputs.prepare_inputs(self.db, self.cid, plan, records, resources)
        self.assertEqual(statements, [])
        self.reader.assert_not_called()

    def test_paths_and_real_file_loads(self):
        cells = self.cells()
        model = self.resource("model.npy")
        config = self.resource("settings.json")
        np.save(self.resources_dir / "model.npy", np.array([7, 8]))
        (self.resources_dir / "settings.json").write_text('{"scale": 2}', encoding="utf-8")
        resolve = self.resolver()
        cell_path = self.directory / "uploads/cells.h5ad"
        model_path = self.resources_dir / "model.npy"
        operation = {"id": new_id(), "parameters": {"input": ref(cells), "model": ref(model)}}
        tool = {"parameters": {"input": {"type": "path"}, "model": {"type": ["string", "path"]}}}
        self.assertEqual(inputs.resolve_parameters(operation, tool, resolve),
                         {"input": str(cell_path), "model": str(model_path)})
        self.reader.assert_not_called()
        data = resolve(cells, {"type": "AnnData"})
        self.assertIsInstance(data, anndata.AnnData)
        np.testing.assert_array_equal(data.X, [[1], [2]])
        self.assertIs(resolve(cells, {"type": ["AnnData", "matrix"]}), data)
        self.assertIs(resolve(cells, {"type": ["path", "AnnData"]}), data)
        self.assertEqual(resolve(cells, {"type": "path"}), str(cell_path))
        array = resolve(model)
        np.testing.assert_array_equal(array, [7, 8])
        self.assertIs(resolve(model), array)
        settings = resolve(config)
        self.assertEqual(settings, {"scale": 2})
        self.assertIs(resolve(config), settings)
        self.assertEqual([call.args for call in self.reader.call_args_list], [
            (cell_path, "h5ad", "AnnData"), (model_path, "npy", "models"),
            (self.resources_dir / "settings.json", "json", "models"),
        ])

    def test_direct_content_preserves_values_and_types(self):
        values = [False, 0, None, [], {}, [1, 2], {"nested": [False]}]
        ids = [self.register(content=value) for value in values]
        resolve = self.resolver()
        for identifier, expected in zip(ids, values):
            actual = resolve(identifier)
            self.assertIs(type(actual), type(expected))
            self.assertEqual(actual, expected)
        self.reader.assert_not_called()

    def test_members_follow_live_parent(self):
        owner = self.cells()
        embedding = self.register(content={"ref": owner, "field": "obsm", "key": "embedding"})
        score = self.register(content={"ref": owner, "field": "obs", "key": "score"})
        resolve = self.resolver()
        original = resolve(embedding)
        data = resolve(owner)
        self.assertIs(resolve(owner, field="X"), data.X)
        self.assertIs(resolve(owner, field="obsm", key="embedding"), original)
        self.assertIs(original, data.obsm["embedding"])
        self.assertEqual(resolve(score).tolist(), [3, 4])
        data.obs["score"] = [9, 10]
        data.obsm["embedding"] = np.array([[11], [12]])
        self.assertEqual(resolve(score).tolist(), [9, 10])
        self.assertIs(resolve(embedding), data.obsm["embedding"])
        self.assertIsNot(resolve(embedding), original)
        self.assertEqual(self.reader.call_count, 1)

    def test_nested_parameters_preserve_references_and_literals(self):
        source = self.register(content=[1])
        model = self.resource("model.npy")
        upstream = anndata.AnnData(np.ones((2, 1)))
        producer = {"id": new_id(), "parameters": {
            "data": ref(source), "output_file": "outputs/task/run/op/data.tsv.gz",
            "file": ["outputs/task/run/op/0_a.h5ad", "outputs/task/run/op/1_b.h5ad"],
        }}
        identifier = producer["id"]
        operation = {"id": new_id(), "parameters": {
            "items": [{"a": ref(source), "b": [ref(producer["id"]), ref(source)]}, ref(model)],
            "paths": {"one": {"ref": identifier, "parameter": "output_file"},
                      "all": {"ref": identifier, "parameter": "file"},
                      "first": {"ref": identifier, "parameter": "file", "key": 0}},
            "flag": False, "count": 0, "null": None, "empty": {}, "list": [],
            "literal": {"ref": "text", "extra": []},
        }}
        original = deepcopy(operation)
        tool = {"parameters": {"items": {"type": ["path", "null"]}, "omitted": {"default": 1}}}
        resolve = self.resolver([producer, operation])
        statements = self.trace()
        self.loaded[producer["id"]] = upstream
        result = inputs.resolve_parameters(operation, tool, resolve)
        self.assertEqual(list(result), list(original["parameters"]))
        nested, path = result["items"]
        self.assertEqual(list(nested), ["a", "b"])
        self.assertEqual(nested["a"], [1])
        self.assertIs(nested["b"][0], upstream)
        self.assertIs(nested["b"][1], nested["a"])
        self.assertEqual(path, str(self.resources_dir / "model.npy"))
        params = producer["parameters"]
        expected = [str(self.directory / path) for path in params["file"]]
        self.assertEqual(result["paths"], {
            "one": str(self.directory / params["output_file"]),
            "all": expected, "first": expected[0],
        })
        self.assertIs(result["flag"], False)
        self.assertIs(type(result["count"]), int)
        self.assertEqual(result["count"], 0)
        self.assertIsNone(result["null"])
        self.assertEqual(result["empty"], {})
        self.assertEqual(result["list"], [])
        self.assertEqual(result["literal"], {"ref": "text", "extra": []})
        self.assertEqual(operation, original)
        self.assertEqual(statements, [])
        self.reader.assert_not_called()
