"""Agent state changes with fixed LLM decisions. No network calls."""

import unittest
from unittest.mock import patch

from agent import handle_message
from agent.interaction import missing_parameters, supply_parameters
from agent.context import read_context
from llm.planning import Argument, Operation, Plan, parameter_values
from llm.selection import Details
from runtime_fixture import RuntimeFixture
from storage import conversations, objects, operations, tasks
from web.views import view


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

        retry = self.selection("new", task_id=self.task, task_complete=False, message=None,
                          task_summary="归一化至 5000 后取对数", tools=list(self.tools),
                          objects=[obj["id"]], resources=[], tasks=[])
        answer = Plan(message="确认", more=None, operations=[], task_complete=False,
                      downloads=[], display=[])
        with patch("llm.session.Session.decide", side_effect=[retry,answer]) as request:
            result = handle_message(None, "unused", self.root, self.chat["user_id"], self.cid, "改成五千重跑")
        decision = retry
        self.assertEqual(result["task_id"], decision.task_id)
        self.assertEqual(request.call_args_list[0].args[0]["tasks"], [
            {"id": self.task, "status": "failed", "summary": "归一化和对数转换"}
        ])
        self.assertNotEqual(decision.task_id, self.task)
        new = tasks.get_task(self.db, self.cid, decision.task_id)
        self.assertEqual(new["status"], "pending")
        self.assertEqual(new["summary"], retry.task_summary)
        a, b = operations.list_operations(self.db, new["id"])
        self.assertEqual([a["status"], b["status"]], ["pending", "pending"])
        self.assertTrue({a["id"], b["id"]}.isdisjoint(op["id"] for op in before))
        self.assertEqual(a["parameters"]["adata"], {"ref": obj["id"]})
        self.assertEqual(b["parameters"]["data"], {"ref": a["id"]})
        self.assertEqual(operations.list_operations(self.db, self.task), before)
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task)["status"], "failed")

    def submit(self, text, decision, *plans, **kwargs):
        self.db.commit()
        with patch("llm.session.Session.decide", side_effect=[decision,*plans]) as planner:
            result = handle_message(None, "offline", self.root, self.chat["user_id"],
                                    self.cid, text, **kwargs)
        return result, [call.args[0] for call in planner.call_args_list[1:]]

    def selection(self, action, **changes):
        fields = {k: changes.pop(k, []) for k in ("tools", "objects", "resources", "tasks")}
        more = None if changes.get("message") else Details(**fields)
        return Plan(**(dict(action=action, task_id=self.task, reply_language="en",
                            task_complete=False, task_summary=None, message=None, more=more,
                            operations=[], downloads=[], display=[]) | changes))

    def test_follow_up_includes_previous_message_links_without_binding_next_turn(self):
        task = tasks.get_task(self.db, self.cid, self.task)
        question = conversations.append_message(self.db, self.cid, "user", "解释一下")
        answer = conversations.append_message(self.db, self.cid, "assistant", "分为两组")
        tasks.add_task_messages(self.db, task, [question["id"], answer["id"]])
        other = tasks.create_task(self.db, self.cid, [question["id"]])
        self.db.commit()

        choice = self.selection("ask", task_id=other["id"], message="另一个结果")
        with patch("llm.session.Session.decide", return_value=choice) as request:
            result = handle_message(None, "offline", self.root, self.chat["user_id"],
                                    self.cid, "那另一个呢？")
        previous, reply = request.call_args.args[0]["messages"]
        self.assertCountEqual(previous["task_ids"], [self.task, other["id"]])
        self.assertEqual(reply["task_ids"], [self.task])
        self.assertEqual(result["task_id"], other["id"])

    def test_follow_up_keeps_original_delivery_and_task(self):
        tasks.update_task(self.db, self.cid, self.task, "completed", summary="原目标", reply_language="zh")
        key = objects.create_object(self.db, self.cid, "count", task_id=self.task,
                                    type="integer", format="json", content=42)["id"]
        original = conversations.append_message(self.db, self.cid, "assistant", "完成", [key],
                                                display=[key], downloads=[key])
        task = tasks.get_task(self.db, self.cid, self.task)
        tasks.add_task_messages(self.db, task, original["id"])
        answer = Plan(message="42", operations=[], more=None, task_complete=True,
                      task_summary="不应覆盖", downloads=[key], display=[key])
        result, calls = self.submit("What is the count?", self.selection("ask", objects=[key]), answer)
        self.assertEqual(calls[0]["outputs"][0]["content"], 42)
        self.assertEqual(calls[0]["reply_language"], "en")
        self.assertEqual(result["message"]["attachments"], [])
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task), task)
        history = conversations.read_messages(self.db, self.cid, task_id=self.task)
        self.assertEqual([m["content"] for m in history], ["完成", "What is the count?", "42"])
        self.assertEqual(history[0], original)
        button = self.selection("ask", objects=[key])
        explained, calls = self.submit("重新生成说明", button, answer, task_id=self.task)
        self.assertEqual(calls[0]["current_task_id"], self.task)
        self.assertEqual(calls[0]["reply_language"], "zh")
        self.assertEqual(explained["message"]["attachments"], [])
        shown, _ = self.submit("再次展示和下载", self.selection("present"), answer)
        self.assertEqual(shown["message"]["display"], [key])
        self.assertEqual(shown["message"]["downloads"], [key])
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task), task)

    def test_explicit_query_cannot_advance_pending_work(self):
        oid = self.add("scanpy.pp.pca", n_comps={"ask": True})
        tasks.update_task(self.db, self.cid, self.task, summary="降维", reply_language="zh")
        task = tasks.get_task(self.db, self.cid, self.task)
        before = operations.list_operations(self.db, self.task)
        op = Operation(id=oid, tool="scanpy.pp.pca", parameters=None)
        wrong = Plan(message=None, operations=[op], more=None, task_complete=False,
                     task_summary=None, downloads=[], display=[])
        with self.assertRaisesRegex(ValueError, "查阅"):
            self.submit("重新生成说明", self.selection("new", task_id=None), wrong, task_id=self.task)
        self.assertEqual(tasks.list_tasks(self.db, self.cid), [task])
        self.assertEqual(operations.list_operations(self.db, self.task), before)
        self.assertEqual(conversations.read_messages(self.db, self.cid, task_id=self.task), [])
        answer = self.selection("ask", message="等待补参", task_complete=True, task_summary="无关")
        result, calls = self.submit("还需要什么？", answer)
        self.assertFalse(calls)
        self.assertEqual(result["task_id"], self.task)
        self.assertEqual(tasks.get_task(self.db, self.cid, self.task), task)

    def test_form_matches_reopened_conversation(self):
        obj = objects.create_object(self.db, self.cid, "cells", content={"batch": 1})
        self.register_tool("example", {"parameters": {
            "data": {}, "column": {"required": True}, "copy": {"type": "boolean"},
        }, "outputs": {}})
        oid = self.add("example", data={"ref": obj["id"]}, copy={"ask": True})
        self.db.commit()
        form = handle_message(None, "offline", self.root, self.chat["user_id"], self.cid,
                              task_id=self.task, answers={oid: {"copy": False}})
        reopened = view(self.db, self.chat, None, self.root)["prompts"][self.task]
        self.assertEqual(reopened, {k: form[k] for k in ("missing", "inputs")})
        self.assertEqual(reopened["missing"][0]["inputs"], [obj["id"]])
        self.assertEqual(reopened["inputs"][obj["id"]]["fields"]["keys"], ["batch"])
