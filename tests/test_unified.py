"""Offline integration checks for installed functions, real batches and model protocol."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from catalog import registered
from agent import handle_message
from agent.context import copy_operations, read_context
from llm.planning import Answer, Operation, Plan
from llm.selection import Details
from llm.session import Session
from runtime.functions import arguments, available_names
from runtime.invoke import invoke
from runtime.output import planned_parameters, prepare_output_paths, inplace_refs
from runtime_fixture import RuntimeFixture
from storage import catalog, objects, operations, tasks


def op(name, *, save=True, save_inputs=None, outputs=None, **params):
    return Operation(id=None, tool=name, save=save, save_inputs=save_inputs, outputs=outputs,
                     parameters=[dict(name=k, value=v) for k, v in params.items()])


def ref(key):
    return dict(ref=key, field=None, key=None, parameter=None)


def decision(*ops, message=None):
    return Plan(action="new", reply_language="zh", operations=list(ops), more=None,
                message=message, task_complete=bool(message), display=[], downloads=[])


def inspect_request(*tools, tables=None, objects=None):
    step = decision()
    step.more = Details(tools=list(tools), objects=objects or [], tasks=[], resources=[], tables=tables)
    return step


class UnifiedTest(RuntimeFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        catalog.insert_tools(self.db, registered())
        self.db.commit()

    def submit(self, *steps):
        with patch.object(Session, "decide", side_effect=steps) as model:
            result = handle_message(None, "local", self.root, self.chat["user_id"], self.cid, "计算")
        return result, [c.args[0] for c in model.call_args_list]

    def test_reference_comparison_and_aliases(self):
        from science.atac.regions import chrom_sizes
        from science.atac.fragments import inspect_scATAC_fragments
        path = self.directory / "uploads" / "reads.tsv"
        path.write_text("chr1\t0\t10\tA\t1\nAB123456.2\t1\t4\tB\t1\nchr1\t4\t20\tC\t2\n")
        data = objects.create_object(self.db, self.cid, "reads", path="uploads/reads.tsv",
                                     type="path", format="tsv")
        candidates = []
        for name, size in (("older", 19), ("newer", 20)):
            file = self.directory / "uploads" / (name+".fai")
            file.write_text(f"chr1\t{size}\nchr1_AB123456v2_random\t5\n")
            item = objects.create_object(self.db, self.cid, name, path="uploads/"+file.name,
                                         type="path", format="fai")
            candidates.append(dict(name=name, value=dict(**ref(item["id"]),as_path=True)))
        self.db.commit()
        _, calls = self.submit(decision(op("science.atac.fragments.inspect_scATAC_fragments",
            source=ref(data["id"]), references=dict(entries=candidates))), decision(message="ok"))
        outputs = calls[-1]["outputs"]
        summary = next(o["content"] for o in outputs if o["format"]=="json")
        self.assertEqual(summary["reference[older].out_of_bounds_contigs"], 1)
        self.assertEqual(summary["reference[newer].out_of_bounds_contigs"], 0)
        self.assertEqual(summary["reference[newer].unmatched_records"], 0)
        self.assertEqual(len(outputs), 3)
        check = inspect_scATAC_fragments(path, references={"a":file,"b":file})
        self.assertEqual(check["contigs"].loc["chr1","max_end"], 20)
        for name in ("a","b"):
            self.assertEqual(check["summary"][f"reference[{name}].out_of_bounds_contigs"],0)
        self.assertEqual(chrom_sizes(file,contigs=check["contigs"]), {"chr1":20,"AB123456.2":5})
        self.assertNotIn("AB123456.1",chrom_sizes(file,contigs=["AB123456.1"]))
        file.write_text("chr1_AB123456v2_random\t5\nchr2_AB123456v2_alt\t5\n")
        self.assertNotIn("AB123456.2",chrom_sizes(file,contigs=["AB123456.2"]))

    def test_direct_batch_division_and_reuse(self):
        for values in ([6, 3, 1], [1, 4, 15]):
            result, calls = self.submit(
                decision(op("numpy.sum", a=values, save=False),
                         op("numpy.divide", x1=values, x2=ref(1))),
                decision(message="完成"))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1]["operations"][0]["result"], sum(values))
            output, = result["outputs"]
            np.testing.assert_allclose(np.load(self.directory / output["path"]),
                                       np.array(values) / sum(values))
            self.assertEqual(output["type"], "vector")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM tools WHERE name='numpy.divide'").fetchone()[0], 1)

    def test_no_dynamic_import_and_recover_bad_plan(self):
        result, calls = self.submit(decision(op("os.getcwd")),
                    decision(op("operator.add", a=1, b=2), op("operator.mul", a=ref("discarded"), b=2)),
                    decision(op("operator.truediv", a=12, b=4)), decision(message="3"))
        self.assertEqual(calls[1]["unavailable_tools"], ["os.getcwd"])
        self.assertFalse(calls[2]["executed"])
        self.assertIn("discarded", calls[2]["error"])
        self.assertEqual(len(operations.list_operations(self.db, result["task_id"])), 1)

    def test_saved_input_and_explicit_output(self):
        path = self.directory / "uploads/input.csv"
        path.write_text("sample,count\nA,3\nB,1\n")
        obj = objects.create_object(self.db, self.cid, "input", type="path", format="csv",
                                    path="uploads/input.csv")
        self.db.commit()
        result, calls = self.submit(decision(
            op("pandas.read_csv", filepath_or_buffer=ref(obj["id"]) | {"as_path": True}, save=False),
            op("pandas.DataFrame.sort_values", self=ref(1), by="count", inplace=True,
               save=False, save_inputs=["self"]),
            op("pandas.DataFrame.to_csv", self=ref(1), path_or_buf="counts.csv",
               index=False, save=False, outputs=[dict(parameter="path_or_buf", directory=False)])),
            decision(message="完成"))
        self.assertEqual(len(result["outputs"]), 2)
        self.assertEqual(path.read_text(), "sample,count\nA,3\nB,1\n")
        table = next(r for r in result["outputs"] if r["name"] == "counts")
        self.assertEqual((self.directory / table["path"]).read_text(), "sample,count\nB,1\nA,3\n")
        context = read_context(self.db, self.cid)
        copy_operations(self.db, result["task_id"], self.task, context)
        _, update, write = operations.list_operations(self.db, self.task)
        self.assertEqual(update["save_inputs"], ["self"])
        self.assertEqual(write["parameters"]["path_or_buf"], "counts.csv")
        self.assertEqual(write["outputs"], [{"parameter":"path_or_buf", "directory":False}])

    def test_native_descriptor_registration(self):
        from science.formats.portable import native_files
        root = self.directory
        from web.native_python import preserve
        from scipy.sparse import csr_matrix
        folder = root / "objects"
        folder.mkdir(exist_ok=True)
        receipt = preserve({"matrix":csr_matrix((2,3)), "values":np.arange(3)}, folder, "result")
        (root / "result.json").write_text(json.dumps({"return_value":receipt}))
        records = native_files(root)
        self.assertEqual(records[folder/"result-value-0.npz"], ("matrix", {"shape":[2,3],"sparse":True,"dtype":"float64"}))
        self.assertEqual(records[folder/"result-value-1.npy"][0], "vector")

    def test_repeated_batch_stops_before_execution(self):
        step = decision(op("operator.truediv", a=1, b=2))
        result, calls = self.submit(step, step)
        self.assertEqual(len(operations.list_operations(self.db, result["task_id"])), 1)

    def test_responses_conversation(self):
        client = MagicMock()
        info = {"action":"new","more":{"tools":["numpy.sum"],"objects":[],"tasks":[],"resources":[]}}
        item = SimpleNamespace(type="function_call", name="inspect", arguments=json.dumps(info), call_id="A")
        reason = SimpleNamespace(type="reasoning")
        final = Answer(message="完成", downloads=[], display=[], task_complete=True)
        client.responses.parse.side_effect = [
            SimpleNamespace(output=[reason,item], status="completed"),
            SimpleNamespace(output=[], status="completed", output_parsed=final)]
        session = Session(client, "offline", {"modules":{}})
        with patch("llm.session.tools", return_value=[]):
            self.assertEqual(session.decide({"question": "Hi"}).more.tools, ["numpy.sum"])
            self.assertEqual(session.decide({"tools":[]}).message, "完成")
        first, second = client.responses.parse.call_args_list
        self.assertEqual(first.kwargs["input"], second.kwargs["input"][:-3])
        self.assertEqual(second.kwargs["input"][-3:-1], [reason,item])
        self.assertEqual(second.kwargs["input"][-1]["call_id"], "A")
        self.assertFalse(second.kwargs["store"])

    def test_responses_execute_and_deliver(self):
        client = MagicMock()
        arguments = {"action":"new", "reply_language":"zh",
                     "operations":[op("numpy.divide", x1=[6,3], x2=3).model_dump()]}
        item = SimpleNamespace(type="function_call", name="execute",
                               arguments=json.dumps(arguments), call_id="call-1")
        def respond(**request):
            last = request["input"][-1]
            if last.get("role") == "user":
                return SimpleNamespace(status="completed", output=[item])
            self.assertEqual(last["call_id"], "call-1")
            output, = json.loads(last["output"])["outputs"]
            answer = Answer(message="完成", downloads=[output["id"]], display=[], task_complete=True)
            return SimpleNamespace(status="completed", output=[], output_parsed=answer)
        client.responses.parse.side_effect = respond
        with patch("llm.session.tools", return_value=[]):
            result = handle_message(client, "offline", self.root, self.chat["user_id"], self.cid, "求比值")
        self.assertEqual(client.responses.parse.call_count, 2)
        output, = result["outputs"]
        self.assertEqual(result["message"]["attachments"], [output["id"]])
        np.testing.assert_array_equal(np.load(self.directory / output["path"]), [2,1])

    def test_explicit_paths_and_no_inplace(self):
        tool = {"parameters": {}, "outputs": {"inplace":{"data":{}}}}
        op = {"parameters":{"data":{"ref":"obj"}}, "save_inputs":[]}
        self.assertEqual(list(inplace_refs(op, tool, {}, None)), [])
        self.assertEqual(list(inplace_refs(op, tool, {}, None, potential=True)), ["obj"])
        values = {"folders":["old/a","old/b"], "report":"old/result.txt"}
        specs = [{"parameter":"folders", "directory":True}, {"parameter":"report","directory":False}]
        folder = self.directory / "outputs" / "new"
        recorded = prepare_output_paths(tool, values, self.directory, folder, specs)
        self.assertTrue(all(Path(p).is_dir() and Path(p).parent == folder for p in values["folders"]))
        self.assertEqual(recorded["report"], "outputs/new/result.txt")
        self.assertEqual(planned_parameters(tool, recorded, specs),
                         {"folders":["0_a","1_b"],"report":"result.txt"})

    def test_chat_uses_same_execution(self):
        from llm.providers import ChatProvider
        connection = MagicMock()
        def response(plan):
            message = SimpleNamespace(parsed=plan, refusal=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])
        parse = connection.chat.completions.parse
        parse.side_effect = [response(decision(op("operator.add", a=5, b=3, save=False))),
                             response(decision(message="8"))]
        result = handle_message(ChatProvider(connection), "offline", self.root,
                                self.chat["user_id"], self.cid, "5+3")
        self.assertEqual(result["message"]["content"], "8")
        history = parse.call_args.kwargs["messages"]
        self.assertEqual(history[-2]["role"], "assistant")
        self.assertEqual(json.loads(history[-1]["content"])["operations"][0]["result"], 8)

    def test_native_discovery(self):
        from web.native_python import functions, metadata
        fn = functions("numpy")["divide"]
        record = metadata("divide", fn)
        self.assertEqual([p["name"] for p in record["parameters"] if p["required"]], ["x1","x2"])
        self.assertIs(functions("pandas")["Series.div"], pd.Series.div)

    def test_installed_math(self):
        self.assertIn("pandas.Series.div", set(available_names()))
        self.assertEqual(invoke({"name":"pandas.Series.div"}, {"self":pd.Series([3]),"other":2}).iloc[0], 1.5)
        def fn(a=7, /, b=5, *args, **options):
            return a, b, args, options
        args, kwargs = arguments(fn, {"args":[3], "options":{"flag":False}})
        self.assertEqual(fn(*args, **kwargs), (7,5,(3,),{"flag":False}))

    def test_discovery_is_read_only_and_uses_one_interface(self):
        from web.native_python import metadata, functions
        _, calls = self.submit(inspect_request("numpy.divide"), decision(message="说明"))
        self.assertIsNone(self.db.execute("SELECT id FROM tools WHERE name='numpy.divide'").fetchone())
        api = metadata("divide", functions("numpy")["divide"])
        exposed = calls[1]["tools"][0]["parameters"]
        self.assertEqual({key: row["required"] for key, row in exposed.items()},
                         {p["name"]:p["required"] for p in api["parameters"]})
        self.assertFalse(any("groupby" in key.lower() for key in functions("pandas")))
        self.assertIn("pandas.api.typing.SeriesGroupBy.sum", set(available_names()))

    def test_project_parameters_use_the_callable_in_both_workspaces(self):
        from web.native_python import metadata

        def binarize(adata, copy=True, *, threshold=0, label=None):
            pass

        name = "episcanpy.pp.binarize"
        key = self.db.execute("SELECT id FROM tools WHERE name=?", (name,)).fetchone()[0]
        stored = catalog.load_tools(self.db, key, expand=False)[key]
        self.assertNotIn("required", stored["parameters"]["adata"])
        self.assertNotIn("default", stored["parameters"]["copy"])
        with patch("runtime.functions.resolve_name", return_value=binarize):
            params = catalog.load_tools(self.db, key)[key]["parameters"]
        native = metadata("pp.binarize", binarize, "episcanpy")
        self.assertEqual(native["summary"], stored["summary"])
        self.assertEqual([p["name"] for p in native["parameters"]], list(params))
        for item in native["parameters"]:
            spec = params[item["name"]]
            self.assertEqual(item["required"], spec["required"])
            self.assertEqual(item["default_known"], "default" in spec)
            if item["default_known"]:
                self.assertEqual(item["default"], spec["default"])
        self.assertEqual(params["adata"]["type"], "AnnData")
        self.assertEqual(params["adata"]["description"], native["parameters"][0]["help"])
        self.assertEqual(native["parameters"][0]["save_when"], {"copy": False})
        self.assertIs(params["copy"]["default"], True)
        self.assertEqual(params["threshold"]["default"], 0)
        self.assertIsNone(params["label"]["default"])

    def test_native_saved_array_preserves_dtype(self):
        from web.native import prepare
        from web.native_python import construct
        file = self.directory / "uploads" / "sample.npy"
        data = np.array([1, 7], dtype=np.int16)
        np.save(file, data)
        obj = objects.create_object(self.db, self.cid, "sample", type="vector", format="npy",
                                    path=file.relative_to(self.directory))
        binding = {"adapter":"saved", "resource_id":obj["id"]}
        prepare(self.db, self.cid, {"inputs":{"x":binding}})
        value = construct(dict(binding, path=str(file)), self.directory)
        self.assertEqual(value.dtype, data.dtype)
        np.testing.assert_array_equal(value, data)

    def test_native_omission_and_keyword_aliases(self):
        from catalog import tools
        where = tools()["numpy.where"]
        condition = [True, False, True]
        from web.worker import native
        native(self.root, self.chat, {"tool_id": where["id"], "parameters":{"condition":condition}})
        stored, = objects.list_objects(self.db, self.cid)
        result, _ = self.submit(decision(op("numpy.where", condition=condition)), decision(message="完成"))
        ai, = result["outputs"]
        for row in (stored, ai):
            np.testing.assert_array_equal(np.load(self.directory / row["path"]), [0, 2])
        np.testing.assert_array_equal(invoke(where, dict(condition=condition, x=1, y=2)), [1, 2, 1])
        for params in (dict(stop=4), dict(start=1, stop=4)):
            np.testing.assert_array_equal(invoke({"name": "numpy.arange"}, params), np.arange(**params))

        def slots(a, b=None, c=3, /):
            pass
        self.assertEqual(arguments(slots, {"a": 1}), ([1], {}))
        self.assertEqual(arguments(slots, {"a": 1, "b": None}), ([1, None], {}))
        self.assertEqual(arguments(slots, {"a": 1, "c": 5}), ([1, None, 5], {}))

    def test_installed_ufunc_signature(self):
        import inspect
        from runtime.functions import public_signature
        try:
            signature = inspect.signature(np.divide)
        except (ValueError, TypeError):
            signature = None
        if signature and "where" in signature.parameters:
            self.assertEqual(public_signature(np.divide), signature)
        for options in (dict(dtype="float32"), dict(kwargs={"dtype": "float32"})):
            result = invoke({"name": "numpy.divide"}, dict(x1=[1], x2=2, **options))
            self.assertEqual(result.dtype, np.float32)

    def test_tool_prefix_and_doc_summary(self):
        from llm.selection import initial_information
        from runtime.functions import interface
        context = read_context(self.db, self.cid)
        context["current"] = {}
        before, _ = initial_information(context)
        key = context["tool_ids"]["scanpy.pp.pca"]
        context["tools"][key] = dict(context["tools"][key], summary="expanded", parameters={})
        self.assertEqual(initial_information(context)[0], before)

        # A new operation needs an identity, not a new entry in the next prompt.
        name = "scanpy.pl.umap"
        tool_id = catalog.ensure_tool(self.db, name)
        operations.create_operation(self.db, self.task, tool_id)
        self.db.commit()
        fresh = read_context(self.db, self.cid)
        fresh["current"] = {}
        self.assertEqual(fresh["tool_ids"][name], tool_id)
        self.assertEqual(initial_information(fresh)[0], before)
        self.assertIn("pca", before["modules"]["scanpy.pp"])
        self.assertIn("divide", before["modules"]["numpy"])

        def plot(x):
            pass
        plot.__doc__ = "Plot data.\n    \nParameters\n----------\nx : int\n    Input values."
        api = interface("plot", plot)
        self.assertEqual(api["summary"], "Plot data.")
        self.assertIn("Input values.", api["parameters"][0]["help"])

    def test_repair_duplicate_labels_preserves_strata(self):
        frame = pd.DataFrame({"feature": ["x", "y", "x"], "sample": ["s1", "s1", "s2"]})
        frame.to_csv(self.directory/"uploads"/"input.csv")
        src = objects.create_object(self.db, self.cid, "input", path="uploads/input.csv",
                                    type="table", format="csv")["id"]
        self.db.commit()
        result, calls = self.submit(
            decision(op("pandas.DataFrame.set_index", self=ref(src), keys="feature", save=False),
                     op("pandas.DataFrame.filter", self=ref(1), items=["x"], axis=0)),
            decision(op("pandas.Series.eq", self=dict(ref(src), key="feature"), other="x", save=False),
                     op("operator.getitem", a=ref(src), b=ref(1))),
            decision(message="完成"))
        self.assertTrue(calls[1]["can_replan"])
        self.assertIn("duplicate", calls[1]["operations"][-1]["error"])
        self.assertEqual(calls[2]["outputs"][0]["content"]["preview_csv"], frame.iloc[[0, 2]].to_csv())
        self.assertEqual(len(result["message"]["attachments"]), 1)
        self.assertEqual(len(tasks.task_chain(tasks.continuations(self.db, self.cid), result["task_id"])), 2)

    def test_inline_table_then_inspect(self):
        # The reply after execution already has both results. Asking again must not re-read them.
        def step(info, images):
            calls.append(info)
            if len(calls) == 1:
                return decision(op("numpy.where", condition=[True, False, True]),
                                op("pandas.DataFrame", data=[["A"], ["B"]], columns=["sample"]))
            if len(calls) == 2:
                return inspect_request(tables=[o["id"] for o in info["outputs"]])
            return decision(message="完成")

        calls = []
        with patch.object(Session, "decide", side_effect=step), patch("runtime.inputs.read_data", side_effect=AssertionError):
            handle_message(None, "local", self.root, self.chat["user_id"], self.cid, "计算")
        self.assertEqual(len(calls), 3)
        csv = {o["type"]: o["content"]["preview_csv"] for o in calls[1]["outputs"]}
        self.assertEqual(csv["vector"], pd.Series([0, 2]).to_frame().to_csv())
        self.assertEqual(csv["table"], pd.DataFrame({"sample":["A", "B"]}).to_csv())
        self.assertNotIn("preview_csv", str(calls[2]))

    def test_inline_budget_never_truncates_tables(self):
        texts = ["a" * 600, "b" * 600]
        result, calls = self.submit(decision(*(op("pandas.DataFrame", data=[s], columns=["text"])
                                              for s in texts)), decision(message="完成"))
        shown, = [o["content"]["preview_csv"] for o in calls[1]["outputs"] if "content" in o]
        self.assertIn(shown, [pd.DataFrame({"text":[s]}).to_csv() for s in texts])
        self.assertEqual(len(result["outputs"]), 2)
        self.assertNotIn("preview_csv", str(objects.list_objects(self.db, self.cid)))

    def test_large_result_stays_on_demand(self):
        table = pd.DataFrame({"n": range(180)})
        long_cell = pd.DataFrame({"text":["A" * 2000]})
        result, calls = self.submit(decision(
            op("pandas.DataFrame", data=list(range(180)), columns=["n"]),
            op("pandas.DataFrame", data=["A" * 2000], columns=["text"])), decision(message="完成"))
        self.assertNotIn("preview_csv", str(calls[1]))
        ids = [o["id"] for o in result["outputs"]]
        _, calls = self.submit(inspect_request(tables=ids), decision(message="完成"))
        texts = [o["content"]["preview_csv"] for o in calls[1]["objects"]]
        self.assertCountEqual(texts, [table.to_csv(), long_cell.to_csv()])

    def test_task_details_download_and_editor_inputs(self):
        from fastapi.testclient import TestClient
        from web.app import create_app
        from web.worker import native
        key = self.db.execute("SELECT id FROM tools WHERE name='numpy.where'").fetchone()[0]
        native(self.root, self.chat, {"tool_id":key, "parameters":{"condition":[True, False, True]}})
        source, = objects.list_objects(self.db, self.cid)
        result, _ = self.submit(decision(op("numpy.multiply", x1=ref(source["id"]), x2=10)),
                                decision(message="完成"))
        app = create_app({"data_root": self.root, "web_user":"researcher"})
        with TestClient(app) as client:
            for tid in (source["task_id"], result["task_id"]):
                url = f"/api/chats/{self.cid}/tasks/{tid}"
                details = client.get(url)
                download = client.get(url + "?download=true")
                self.assertEqual((details.status_code, download.status_code), (200, 200))
                self.assertIn("evidence-report.json", download.headers["Content-Disposition"])
                self.assertEqual(details.json(), download.json())
                record = details.json()
                operation, = record["operations"]
                self.assertEqual(client.get("/api/tools/" + operation["tool_id"]).status_code, 200)
                self.assertEqual(record["outputs"][0]["task_id"], tid)
            self.assertEqual(record["inputs"][0]["id"], source["id"])
            self.assertEqual(operation["parameters"]["x2"], 10)

    def test_sequence_links_follow_referenced_inputs(self):
        from web.views import sequence_links
        first = self.add("test.attribute", target="T")
        last = self.add("test.compare", profiles=[{"ref":"source"}])
        files = [dict(id="source", producer=first, sequence="attribution", format="csv"),
                 dict(id="matches", producer=last, sequence="motif", format="csv")]
        sequence_links(self.db, self.cid, files)
        self.assertEqual(files[1]["related"], ["source"])

    def test_saved_plot_reuses_native_png(self):
        from matplotlib.figure import Figure
        from runtime.output import save_outputs
        figure = Figure()
        axes = list(figure.subplots(1, 2))
        tool = dict(name="scanpy.pl.embedding", outputs={}, parameters={})
        key = self.db.execute("SELECT id FROM tools WHERE name=?", (tool["name"],)).fetchone()[0]
        step = operations.create_operation(self.db, self.task, key, {"save":"_overview.png"})
        oid = step["id"]
        folder = self.directory / "outputs" / self.task
        (folder / oid).mkdir(parents=True)
        figure.savefig(folder / oid / "umap_overview.png")
        with patch.object(figure, "savefig", side_effect=AssertionError("Repeated export")):
            save_outputs(self.db, self.directory, folder, self.cid, self.task, [step],
                         {key:tool}, {}, {}, {oid:axes + [np.array([1, 2])]})
        self.assertEqual(len(list(folder.rglob("*.png"))), 1)
        self.assertEqual(len(list(folder.rglob("*.npy"))), 1)
        from science.formats.portable import saved_plot
        self.assertIsNone(saved_plot(axes, folder / oid, "_missing.png"))
        self.assertIsNone(saved_plot(axes + [Figure()], folder / oid, "_overview.png"))
        # AI renders PNG for visual inspection even if the native file is SVG.
        figure.savefig(folder / oid / "umap_overview.svg")
        self.assertIsNone(saved_plot(axes, folder / oid, "_overview.svg"))

    def test_native_saved_svg_and_png(self):
        from contextlib import chdir
        import anndata as ad
        import scanpy as sc
        from web import native_python
        self.addCleanup(setattr, sc.settings, "figdir", sc.settings.figdir)
        cells = ad.AnnData(np.eye(6))
        cells.obsm["X_umap"] = np.arange(12).reshape(6, 2)
        cells.obs["sample"] = ["A", "B"] * 3
        for ext in ("svg", "png"):
            stage = self.directory / ext
            (stage / "objects").mkdir(parents=True)
            (stage / "work").mkdir()
            params = dict(adata=cells, basis="umap", color=["sample", "0"], show=False, save="_check." + ext)
            with chdir(stage):
                native_python.invoke(dict(package="scanpy", function="pl.embedding",
                                          parameters=params, inputs={}, stage=str(stage)))
            for fmt in ("svg", "png"):
                self.assertEqual(len(list(stage.rglob("*." + fmt))), 1)
            items = json.loads((stage / "result.json").read_text())["return_value"]["items"]
            self.assertEqual(items[0]["images"], items[1]["images"])
            self.assertEqual(items[0]["images"][ext], "work/umap_check." + ext)

    def test_same_name_labels_follow_inputs(self):
        from web.views import label_duplicates
        files = []
        for key in ("groupA", "groupB"):
            oid = self.add("test.read", path={"ref": key})
            files.extend([dict(id=key, name=key+".csv", producer=None),
                          dict(id=oid+"-file", name="same.csv", producer=oid)])
        label_duplicates(self.db, files)
        self.assertIn("groupA.csv", files[1]["label"])
        self.assertIn("groupB.csv", files[3]["label"])
        self.assertEqual(files[1]["name"], files[3]["name"])
        self.assertNotIn("label", files[0])

    def test_explicit_positional_fallback_without_signature(self):
        from runtime.functions import describe_function
        record = next(t for t in registered() if t["name"] == "numpy.where")
        with patch("runtime.functions.public_signature", side_effect=ValueError):
            self.assertEqual(describe_function(record), record)
        self.assertTrue(record["parameters"]["condition"]["positional"])

    def test_correct_only_wrong_pending_id(self):
        key = self.db.execute("SELECT id FROM tools WHERE name='numpy.sum'").fetchone()[0]
        pending = operations.create_operation(self.db, self.task, key, {"a":[1,2]})
        self.db.commit()
        step = decision(Operation(id="unknown", tool="numpy.sum", parameters=None))
        step.action, step.task_id = "continue", self.task
        fixed = step.model_copy(deep=True)
        fixed.operations[0].id = pending["id"]
        result, calls = self.submit(step, fixed, decision(message="3"))
        self.assertFalse(calls[1]["executed"])
        self.assertEqual(result["message"]["content"], "3")
        only, = operations.list_operations(self.db, self.task)
        self.assertEqual((only["id"], only["status"]), (pending["id"], "completed"))

    def test_table_once_per_request(self):
        path = self.directory / "uploads/input.csv"
        path.write_text("sample,count\nA,3\nB,1\n")
        obj = objects.create_object(self.db, self.cid, "input", type="path", format="csv",
                                    path="uploads/input.csv")
        self.db.commit()
        _, calls = self.submit(inspect_request(tables=[obj["id"]]),
                    inspect_request("numpy.sum", tables=[obj["id"]]), decision(message="完成"))
        self.assertIn("preview_csv", str(calls[1]))
        self.assertNotIn("preview_csv", str(calls[2]))

    def test_index_roundtrip_and_cross_batch(self):
        from science.formats.properties import get_properties
        from science.formats.writers import write_data
        from science.formats.readers import read_data
        for data in [pd.Index(["001","NA","002","001"], name="cell"),
                     pd.Index([], dtype=object), pd.Index([2,1,2]),
                     pd.MultiIndex.from_tuples([("A","01"), ("B","03")], names=["sample","cell"])]:
            file, kind, fmt = write_data(data, self.directory/"uploads"/"values")
            props = get_properties(data, saved=True)
            pd.testing.assert_index_equal(read_data(file,fmt,kind,csv_schema=props["csv_schema"]), data)
        obj = objects.create_object(self.db, self.cid, "left", type="Index", format="csv",
                    path=file.relative_to(self.directory), properties=props)
        self.db.commit()
        result, _ = self.submit(decision(op("pandas.Index.intersection", self=ref(obj["id"]),
                    other=ref(obj["id"]))), decision(message="完成"))
        saved, = result["outputs"]
        self.assertEqual(saved["type"], "Index")
        _, calls = self.submit(decision(op("pandas.Index.equals", self=ref(saved["id"]),
                    other=ref(obj["id"]), save=False)), decision(message="相等"))
        self.assertTrue(calls[1]["operations"][0]["result"])

    def test_failed_export_keeps_independent_results(self):
        with patch("runtime.execute.invoke", side_effect=[object(), 4]):
            result, _ = self.submit(decision(op("numpy.sum", a=[1,2]), op("numpy.sum", a=[3,4])),
                                     decision(message="部分成功"))
        tid = result["task_id"]
        self.assertEqual(tasks.get_task(self.db, self.cid, tid)["status"], "failed")
        failed, ok = operations.list_operations(self.db, tid)
        self.assertIn("export failed", failed["error"])
        self.assertEqual(ok["status"], "completed")
        only, = result["outputs"]
        self.assertEqual(json.loads((self.directory/only["path"]).read_text()), 4)

    def test_native_index_to_next_call(self):
        from contextlib import chdir
        from web.native_python import invoke as native_invoke
        from web.worker import native
        from science.formats.readers import read_data

        def launch(package, stage, args, mounts):
            # Exercise the real adapters using temporary files without requiring Linux namespaces.
            request = json.loads(Path(args[0]).read_text())
            (stage / "objects").mkdir()
            (stage / "work").mkdir(exist_ok=True)
            for source, dest in mounts:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(source)
            with chdir(stage):
                native_invoke(request)

        def run(name, inputs, **parameters):
            body = dict(package="pandas", function=name, parameters=parameters,
                        inputs=inputs, outputs={}, save_inputs=[])
            with patch("web.native.launch", side_effect=launch):
                native(self.root, self.chat, {"native":body})
            return [item for item in objects.list_objects(self.db, self.cid) if item["type"]=="Index"][-1]

        first = run("Index.intersection", {"self":{"adapter":"value", "value":["002","007","003"]}},
                    other=["002","003"])
        second = run("Index.repeat", {"self":{"adapter":"dataframe","resource_id":first["id"]}}, repeats=2)
        self.assertNotEqual(first["id"], second["id"])
        idx = read_data(self.directory/second["path"], "csv", "Index", csv_schema=second["properties"]["csv_schema"])
        self.assertEqual(idx.tolist(), ["002","002","003","003"])

    def test_new_batch_does_not_repeat_its_task_on_inspect(self):
        result, calls = self.submit(decision(op("numpy.sum", a=[1,2])),
                        inspect_request("numpy.mean"), decision(message="完成"))
        self.assertEqual(calls[2]["tasks"], [])
        self.assertEqual(calls[2]["outputs"], [])
        self.assertEqual(len(result["outputs"]), 1)

    def test_rejected_submission_does_not_register_function(self):
        _, calls = self.submit(decision(op("operator.truediv", a=ref("missing"), b=3)),
                               decision(message="需要有效输入"))
        self.assertFalse(calls[1]["executed"])
        self.assertIsNone(self.db.execute("SELECT id FROM tools WHERE name='operator.truediv'").fetchone())
