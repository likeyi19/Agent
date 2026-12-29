"""工具查询、原生取值与图例保存的离线回归。"""

import unittest
from unittest.mock import patch

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.image import imread

from agent.context import read_context
from agent.research import research
from llm.planning import Operation, Plan
from llm.selection import Details
from runtime.inputs import make_input_resolver, resolve_parameters
from runtime.invoke import invoke
from runtime_fixture import RuntimeFixture
from science.formats.writers import write_data
from storage.tasks import update_task


def details(*tools):
    return Details(tools=list(tools), objects=[], resources=[], tasks=[])


def answer(*operations, more=None, message=None):
    return Plan(operations=list(operations), more=more, message=message,
                task_complete=bool(message), task_summary=None, downloads=[], display=[])


class DataPlanningTest(RuntimeFixture, unittest.TestCase):
    def run_decisions(self, initial, *decisions):
        self.db.commit()
        context = read_context(self.db, self.cid)
        context["current"] = {"role": "user", "content": "查询"}
        with patch("llm.session.Session.decide", side_effect=[answer(more=initial), *decisions]) as ask:
            result = research(None, "offline", self.root, self.chat, context, self.task)
        return result, [call.args[0] for call in ask.call_args_list[1:]]

    def test_feedback_survives_more_and_execution(self):
        self.register_tool("operator.getitem", {"parameters": {"a": {}, "b": {}}, "outputs": {}})
        missing = Operation(id=None, tool="absent.c", parameters=[])
        getitem = Operation(id=None, tool="operator.getitem", save=False, parameters=[
            {"name": "b", "value": 1}, {"name": "a", "value": [3, 7]},
        ])
        result, requests = self.run_decisions(
            details("absent.a"), answer(more=details("absent.b")), answer(missing),
            answer(more=details()), answer(more=details("operator.getitem")),
            answer(getitem), answer(message="7"),
        )
        self.assertEqual(result["message"]["content"], "7")
        self.assertEqual([r.get("unavailable_tools") for r in requests[:3]],
                         [["absent.a"], ["absent.b"], ["absent.c"]])
        self.assertEqual(requests[-1]["operations"][0]["result"], 7)
        self.assertNotIn("tools", requests[-1])
        _, next_requests = self.run_decisions(details(), answer(message="完成"))
        self.assertNotIn("unavailable_tools", next_requests[0])

    def test_repeated_empty_more_pauses(self):
        update_task(self.db, self.cid, self.task, reply_language="zh")
        result, requests = self.run_decisions(details(), answer(more=details()))
        self.assertEqual(len(requests), 1)
        self.assertIn("暂停", result["message"]["content"])

    def test_nested_member_and_extreme_labels(self):
        table = pd.DataFrame({"count": [2, 9, 2]}, index=["B", "T", "M"])
        loaded = {"split": {"assignments": table}}
        resolve = make_input_resolver(self.root, self.directory, {}, {}, loaded, {})
        op = {"parameters": {"b": "count", "a": {"ref": "split", "key": "assignments"}}}
        tool = {"name": "operator.getitem", "parameters": {"a": {}, "b": {}}}
        counts = invoke(tool, resolve_parameters(op, tool, resolve))
        pd.testing.assert_series_equal(counts, table["count"])
        self.assertEqual(invoke({"name": "pandas.Series.idxmin"}, {"self": counts}), "B")
        self.assertEqual(invoke({"name": "pandas.Series.idxmax"}, {"self": counts}), "T")

    def test_external_legend_in_saved_png(self):
        fig = Figure(figsize=(3, 2))
        ax = fig.subplots()
        ax.plot([1, 2], label="Outside legend")
        ax.legend(loc="center left", bbox_to_anchor=(1.2, 0.5))
        path, _, _ = write_data(fig, self.directory / "legend")
        self.assertGreater(imread(path).shape[1], fig.bbox.width)
