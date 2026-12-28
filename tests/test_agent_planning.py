"""Agent state changes with fixed LLM decisions. No network calls."""

import unittest
from unittest.mock import patch

from agent.interaction import missing_parameters, supply_parameters
from agent.first_turn import first_turn, read_context
from llm.planning import Argument, parameter_values
from llm.selection import Selection
from runtime_fixture import RuntimeFixture
from storage import conversations, objects, operations, tasks


class PlanningTest(RuntimeFixture, unittest.TestCase):
    def test_choose_optional_parameter(self):
        arg = Argument(name="n_comps", value={"ask": True})
        obj = objects.create_object(self.db, self.cid, "input", content=[[1, 2], [3, 4]])
        oid = self.add("scanpy.pp.pca", data={"ref": obj["id"]}, **parameter_values([arg], {}))
        context = read_context(self.db, self.cid)
        plan = supply_parameters(self.db, context, self.task, {oid: {"n_comps": 1}})
        self.assertEqual([op["id"] for op in plan], [oid])
        self.assertEqual(operations.get_operation(self.db, self.task, oid)["parameters"]["n_comps"], 1)
        self.assertFalse(missing_parameters(plan, context["tools"]))
        del plan[0]["parameters"]["n_comps"]
        self.assertFalse(missing_parameters(plan, context["tools"]))

    def test_retry_failed_task_copies_pending_tail_and_remaps_references(self):
        original = conversations.append_message(self.db, self.cid, "user", "归一化后取对数")
        tasks.add_task_messages(self.db, tasks.get_task(self.db, self.cid, self.task), original["id"])
        obj = objects.create_object(self.db, self.cid, "counts", content=[[1, 2], [3, 4]])
        first = self.add("scanpy.pp.normalize_total", adata={"ref": obj["id"]},
                         target_sum=10000, copy=True)
        self.add("scanpy.pp.log1p", data={"ref": first})
        operations.update_operation(self.db, self.task, first, status="failed", error="interrupted")
        tasks.update_task(self.db, self.cid, self.task, "failed", summary="归一化和对数转换")
        before = operations.list_operations(self.db, self.task)
        self.db.commit()

        retry = Selection(new_task=True, task_id=self.task, task_complete=False, message=None,
                          task_summary="归一化至 5000 后取对数", tools=list(self.tools),
                          objects=[obj["id"]], resources=[], tasks=[])
        with patch("llm.selection.ask", return_value=retry) as request:
            decision, context = first_turn(None, "unused", self.root, self.cid, "改成五千重跑")
        self.assertEqual(request.call_args.args[3]["tasks"], [
            {"id": self.task, "status": "failed", "summary": "归一化和对数转换"}
        ])
        self.assertNotEqual(decision.task_id, self.task)
        new = tasks.get_task(self.db, self.cid, decision.task_id)
        self.assertEqual(new["status"], "pending")
        self.assertEqual(new["summary"], retry.task_summary)
        a, b = context["plans"][new["id"]]
        self.assertEqual([a["status"], b["status"]], ["pending", "pending"])
        self.assertTrue({a["id"], b["id"]}.isdisjoint(op["id"] for op in before))
        self.assertEqual(a["parameters"]["adata"], {"ref": obj["id"]})
        self.assertEqual(b["parameters"]["data"], {"ref": a["id"]})
        self.assertEqual(operations.list_operations(self.db, self.task), before)
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task)["status"], "failed")
