"""Exercise retry with a temporary database, real outputs and no external requests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from agent import handle_message
from agent.notices import notice
from fastapi.testclient import TestClient
from llm.planning import Plan
from storage import conversations, objects, tasks
from storage.database import connect
from storage.operations import create_operation, list_operations, update_operation
from web.app import create_app
from web.jobs import Job


def decision(x=None):
    ops = [] if x is None else [dict(id=None, tool="math.sqrt", parameters=[dict(name="x", value=x)])]
    return Plan(message=None if ops else "done", more=None, operations=ops,
                task_complete=not ops, downloads=[], display=[])


def reference(key):
    return dict(ref=key, field=None, parameter=None, key=None)


class Resume(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.client = self.open()
        self.chat = self.client.post("/api/chats", json={}).json()
        self.cid = self.chat["id"]
        self.url = "/api/chats/" + self.cid
        self.folder = conversations.conversation_dir(self.root, self.chat)
        with connect(self.root) as db:
            db.execute("""INSERT INTO tools(id,name,summary,parameters)
                          VALUES('sqrt','math.sqrt','sqrt','{"x":{"required":true}}')""")

    def open(self):
        return self.enterContext(TestClient(create_app(dict(data_root=self.root))))

    def submit(self, rid, **fields):
        with patch("web.app.Job") as job:
            job.return_value.running = False
            r = self.client.post(self.url+"/run", json=dict(request_id=rid,profile_id="gpt-6.2-sol",**fields))
            r.raise_for_status()
            return job.call_args.args[2] if job.called else None

    def run_request(self, request, *replies):
        with patch("llm.session.Session.decide",side_effect=replies) as decide:
            handle_message(None, "offline", self.root, self.chat["user_id"], self.cid,
                           **{k:v for k,v in request.items() if k!="request_id"})
            return decide.call_args_list

    def record_disconnect(self, request):
        reader = MagicMock()
        reader.recv.side_effect = [("error","APIConnectionError: private"), EOFError()]
        job = SimpleNamespace(root=self.root,cid=self.cid,message_id=request["message_id"],
                              process=MagicMock(exitcode=0),after=(0,0),error=None,cancelled=False)
        Job.wait(job,reader)

    def seed(self, status="pending"):
        mid = self.submit("first",content="finish the analysis")["message_id"]
        with connect(self.root) as db:
            t = tasks.create_task(db,self.cid,mid,status,summary="analysis",reply_language="zh")
            tid = t["id"]
            steps = []
            for x in [4,9,16,25]:
                op = create_operation(db,tid,"sqrt",{"x":x})
                update_operation(db,tid,op["id"],status="completed")
                steps.append(op["id"])
            ids = []
            for i in range(5):
                name = f"output{i}.json"
                (self.folder/name).write_text(str(i+5))
                ids.append(objects.create_object(db,self.cid,Path(name).stem,task_id=tid,path=name,type="integer",
                    format="json",properties={"source":[steps[min(i,3)]]})["id"])
            text = notice("zh","incomplete")+" "+notice("zh","saved")
            reply = conversations.append_message(db,self.cid,"assistant",text,ids)
            tasks.add_task_messages(db,t,reply["id"])
            conversations.update_request(db,self.cid,mid,state="failed",query="ask",target=tid,
                                         reply=reply["id"],error="APIConnectionError")
            if status=="failed":
                op = create_operation(db,tid,"sqrt",{"x":-1})
                update_operation(db,tid,op["id"],status="failed")
            return mid,tid,ids,list_operations(db,tid)

    def assert_chat_title(self, expected):
        self.assertEqual(self.client.get(self.url).json()["title"], expected)
        history = self.client.get("/api/chats").json()
        self.assertEqual(next(c["title"] for c in history if c["id"] == self.cid), expected)

    def test_model_confirmation_and_reopen(self):
        from catalog import registered
        from storage.catalog import insert_tools
        from test_unified import decision as plan, op
        import anndata as ad
        import numpy as np

        name = "science.models.extract_cell_embeddings"
        with connect(self.root) as db:
            insert_tools(db, [t for t in registered() if t["name"] == name], update=True)
        req = self.submit("review", content="提取细胞表示")
        proposed = plan(op(name, adata="data", weights="weights", method="epiagent", seed=99))
        proposed.task_summary = "提取细胞表示"
        with patch("runtime.execute.invoke", return_value=ad.AnnData(X=np.ones((2,2)))) as call:
            self.run_request(req, proposed)
            call.assert_not_called()
            self.client = self.open()
            view = self.client.get(self.url).json()
            tid, = view["prompts"]
            group, = view["prompts"][tid]["review"]
            params = {v["name"]: v["initial"] for v in group["fields"]}
            self.assertEqual(params, dict(batch_size=4, seed=99, device="cuda", max_length=8192))
            params["batch_size"] = 7
            oid = group["fields"][0]["operation_id"]
            submitted = self.submit("confirm", task_id=tid, answers={oid:params})
            self.assertEqual(len(self.run_request(submitted, decision())), 1)
            call.assert_called_once()
            self.assertEqual(call.call_args.args[1]["batch_size"], 7)
            self.assertNotIn("max_length", call.call_args.args[1])
            self.assertFalse(self.client.get(self.url).json()["prompts"])

    def test_first_result_names_chat_once(self):
        mid, _, _, _ = self.seed()
        self.assert_chat_title("")
        answer = decision()
        answer.result_title = "  首次结果  "
        self.assertEqual(len(self.run_request(self.submit("retry", retry_message_id=mid), answer)), 1)
        self.assert_chat_title("首次结果")
        with connect(self.root) as db:
            other = tasks.create_task(db, self.cid)
            tasks.update_task(db, self.cid, other["id"], "completed", result_title="后续结果")
        self.assert_chat_title("首次结果")
        self.client.post(self.url+"/rename", json={"title":"手动改名"}).raise_for_status()
        self.client = self.open()
        self.assert_chat_title("手动改名")

    def test_manual_chat_title_before_first_result(self):
        mid, _, _, _ = self.seed()
        self.client.post(self.url+"/rename", json={"title":"我的对话"}).raise_for_status()
        answer = decision()
        answer.result_title = "结果一"
        self.run_request(self.submit("retry", retry_message_id=mid), answer)
        self.assert_chat_title("我的对话")
        self.assertEqual(self.client.get(self.url).json()["tasks"][0]["result_title"], "结果一")

    def test_v7_restart_and_replay(self):
        mid,tid,ids,before = self.seed()
        self.client = self.open()
        view = self.client.get(self.url).json()
        self.assertFalse(view["messages"][0]["request"].get("query"))
        req = self.submit("second",retry_message_id=mid)
        self.assertEqual((req["task_id"],req["message_id"],req["query"]),(tid,mid,None))
        self.assertIsNone(self.submit("second",retry_message_id=mid))
        from runtime import execute
        with patch("runtime.execute._invoke", wraps=execute._invoke) as call:
            log = self.run_request(req,decision(25),decision(reference(ids[-1])),decision())
            self.assertEqual(call.call_count,1)
            self.assertEqual(call.call_args.args[1],{"x":9})
        info = log[0].args[0]
        self.assertEqual(info["current"]["content"],"finish the analysis")
        self.assertEqual(len(info["target"]["tasks"][0]["operations"]),4)
        self.assertEqual({o["id"] for o in info["target"]["outputs"]},set(ids))
        self.assertFalse(log[1].args[0]["executed"])
        with connect(self.root) as db:
            self.assertEqual(len(tasks.list_tasks(db,self.cid)),1)
            self.assertEqual(tasks.get_task(db,self.cid,tid)["status"],"completed")
            steps = list_operations(db,tid)
            self.assertEqual(steps[:-1],before)
            self.assertEqual(steps[-1]["parameters"],{"x":{"ref":ids[-1]}})
            outputs = objects.list_objects(db,self.cid,tid)
            self.assertEqual(len(outputs),6)
            self.assertEqual(json.loads((self.folder/outputs[-1]["path"]).read_text()),3)
            self.assertEqual([o["id"] for o in outputs[:-1]],ids)

    def test_titles_use_purpose_for_panels_and_tables(self):
        _, tid, _, _ = self.seed()
        with connect(self.root) as db:
            for i, (title, purpose, kind) in enumerate([(["a", "b"], "样本分布", "figure"),
                                                       ("图题", "绘图", "figure"),
                                                       (None, "比较分支", "table")]):
                op = create_operation(db, tid, "sqrt", {"title":title}, purpose=purpose)
                objects.create_object(db, self.cid, "same", task_id=tid, path=f"out{i}",
                                      type=kind, format="csv" if kind=="table" else "png",
                                      properties={"source":[op["id"]]})
        rows = self.client.get(self.url).json()["objects"][-3:]
        self.assertEqual([r.get("label") or r.get("title") for r in rows], ["样本分布","图题","比较分支"])

    def test_repair_reuses_prior_stages(self):
        _, first, _, _ = self.seed("failed")
        req = self.submit("continue", resume_from=first)
        calls = self.run_request(req, decision(-4), decision(36), decision())
        self.assertTrue(calls[1].args[0]["can_replan"])
        task, = self.client.get(self.url).json()["tasks"]
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["stage_ids"][:2], [first, req["task_id"]])
        self.assertEqual(len(task["stage_ids"]), 3)
        self.assertEqual([s["status"] for s in task["steps"]], ["completed"]*5)
        with connect(self.root) as db:
            self.assertEqual(list_operations(db, req["task_id"])[0]["status"], "failed")

    def test_repair_cannot_repeat_failed_call(self):
        start = decision(-4)
        start.action, start.task_summary = "new", "sqrt"
        repeat = decision(-4)
        repeat.operations[0].purpose = "same call with another title"
        calls = self.run_request(self.submit("start", content="sqrt"), start, repeat, decision())
        self.assertFalse(calls[2].args[0]["executed"])
        with connect(self.root) as db:
            self.assertEqual(len(tasks.list_tasks(db, self.cid)), 1)

    def test_repair_bounded(self):
        start = decision(-4)
        start.action, start.task_summary = "new", "sqrt"
        calls = self.run_request(self.submit("new", content="sqrt"), start, decision(-9), decision())
        self.assertFalse(calls[2].args[0]["can_replan"])
        task, = self.client.get(self.url).json()["tasks"]
        self.assertEqual(task["status"], "failed")
        self.assertEqual(len(task["stage_ids"]), 2)

    def test_disconnect_twice_then_finish_without_replay(self):
        req = self.submit("a",content="sqrt")
        start = decision(16)
        start.action="new"
        start.task_summary="sqrt"
        with self.assertRaises(ConnectionError):
            self.run_request(req,start,ConnectionError())
        self.record_disconnect(req)
        mid = req["message_id"]
        retry = self.submit("b",retry_message_id=mid)
        self.assertIsNone(retry["query"])
        with self.assertRaises(ConnectionError):
            self.run_request(retry,ConnectionError())
        self.record_disconnect(retry)
        again = self.submit("c",retry_message_id=mid)
        with patch("agent.research.run_batch") as run:
            log = self.run_request(again,decision())
            run.assert_not_called()
        self.assertEqual(len(log[0].args[0]["target"]["outputs"]),1)
        view = self.client.get(self.url).json()
        self.assertEqual([t["status"] for t in view["tasks"]],["completed"])
        self.assertEqual([m["role"] for m in view["messages"]],["user","assistant"])

    def test_read_only_retry_stays_read_only(self):
        _,tid,_,_ = self.seed()
        req = self.submit("query",content="explain",task_id=tid)
        self.record_disconnect(req)
        retry = self.submit("again",retry_message_id=req["message_id"])
        self.assertEqual(retry["query"],"ask")
        with patch("agent.research.run_batch") as run, self.assertRaises(ValueError):
            self.run_request(retry,decision(36))
        run.assert_not_called()

    def test_failed_function_keeps_original_and_does_not_copy_steps(self):
        _,tid,ids,before = self.seed("failed")
        req = self.submit("continue",content="finish",resume_from=tid)
        self.assertNotEqual(req["task_id"],tid)
        log = self.run_request(req,decision(reference(ids[-1])),decision())
        self.assertEqual(len(log[0].args[0]["target"]["outputs"]),5)
        with connect(self.root) as db:
            self.assertEqual(list_operations(db,tid),before)
            self.assertEqual(tasks.get_task(db,self.cid,tid)["status"],"failed")
            self.assertEqual([s["status"] for s in list_operations(db,req["task_id"])],["completed"])

    def test_no_withdraw_and_explicit_continue_after_question(self):
        _,tid,ids,before = self.seed()
        self.assertEqual(self.client.post(self.url+"/withdraw",json={"task_id":tid}).status_code,409)
        req = self.submit("question",content="explain",task_id=tid)
        self.run_request(req,decision())
        resume = self.submit("continue",content="finish",resume_from=tid)
        self.assertEqual(resume["task_id"],tid)
        log = self.run_request(resume,decision(reference(ids[0])),decision())
        self.assertEqual(len(log[0].args[0]["target"]["outputs"]),5)
        with connect(self.root) as db:
            self.assertEqual(list_operations(db,tid)[:-1],before)
            self.assertEqual(len(tasks.list_tasks(db,self.cid)),1)

    def test_duplicate_inside_batch_rolls_back_before_execution(self):
        mid,tid,ids,before = self.seed()
        retry = self.submit("resume",retry_message_id=mid)
        batch = decision(49)
        batch.operations.extend(decision(25).operations)
        with patch("agent.research.run_batch") as run:
            log = self.run_request(retry,batch,decision())
            run.assert_not_called()
        self.assertFalse(log[1].args[0]["executed"])
        with connect(self.root) as db:
            self.assertEqual(list_operations(db,tid),before)

    def test_multi_stage_continuation_and_single_answer(self):
        from io import BytesIO
        from zipfile import ZipFile
        from runtime import execute

        _, first, ids, original = self.seed("failed")
        with connect(self.root) as db:
            create_operation(db,first,"sqrt",{"x":100})
        resume = self.submit("resume-1", resume_from=first)
        second = resume["task_id"]
        self.run_request(resume, decision(-4), decision())
        self.client = self.open()
        final = self.submit("resume-2", resume_from=second)
        tid = final["task_id"]
        answer = decision()
        answer.message = "完成"
        answer.result_title = "开方结果"
        answer.result_summary = "**结果** 已生成"
        answer.downloads = [ids[0]]
        with patch("runtime.execute.invoke", wraps=execute.invoke) as call:
            log = self.run_request(final, decision(25), decision(reference(ids[-1])), answer)
            self.assertEqual(call.call_count,1)
            self.assertEqual(call.call_args.args[1],{"x":9})
        self.assertEqual(len(log),3)
        self.assertFalse(log[1].args[0]["executed"])
        self.assertEqual({o["id"] for o in log[0].args[0]["target"]["outputs"]},set(ids))
        self.assertEqual(len(log[0].args[0]["target"]["tasks"]),3)
        view = self.client.get(self.url).json()
        task, = view["tasks"]
        self.assertEqual(task["stage_ids"], [first,second,tid])
        self.assertEqual([s["status"] for s in task["steps"]], ["completed"]*5)
        self.assertEqual(task["result_title"],answer.result_title)
        self.assertEqual(task["result_summary"],answer.result_summary)
        self.assertEqual(view["messages"][-1]["content"],"完成")
        self.assertEqual(view["messages"][-1]["downloads"],[ids[0]])
        url = self.url+"/tasks/"+tid
        data = self.client.get(url).json()
        self.assertEqual(len(data["outputs"]),6)
        self.assertEqual([op["status"] for op in data["operations"]],
                         ["completed"]*4+["failed","pending","failed","completed"])
        with ZipFile(BytesIO(self.client.get(url+"/archive").content)) as z:
            self.assertEqual(len(z.namelist()),6)
            self.assertIn("output0.json",z.namelist())
        primary = self.client.get(url+"/archive", params={"primary":view["messages"][-1]["id"]})
        self.assertIn("-main.zip", primary.headers["Content-Disposition"])
        with ZipFile(BytesIO(primary.content)) as z:
            self.assertEqual(z.namelist(), ["output0.json"])
        self.assertEqual(self.client.get(url+"/archive?primary=missing").status_code, 404)
        with connect(self.root) as db:
            self.assertEqual(list_operations(db,first)[:-1],original)
        self.assertEqual(self.client.post(url+"/rename",json={"title":"  我的结果 "}).status_code,200)
        query=self.submit("why",content="why?",task_id=tid)
        revised=decision()
        revised.result_title="别改名"
        revised.result_summary="别覆盖"
        self.run_request(query,revised)
        task, = self.open().get(self.url).json()["tasks"]
        self.assert_chat_title("开方结果")
        self.assertEqual(task["result_title"],"我的结果")
        self.assertEqual(task["result_summary"],answer.result_summary)
        self.assertEqual(self.client.get(url).json()["task"]["result_title"],"我的结果")
        self.assertEqual(self.client.post(self.url+"/run",json=dict(profile_id="gpt-6.2-sol",
            request_id="stale",resume_from=first)).status_code,409)

    def test_edit_uses_unaffected_results_and_rerun_is_independent(self):
        from runtime import execute
        _,tid,ids,before=self.seed("failed")
        edits={before[0]["id"]:{"set":{"x":49},"omit":[]}}
        revised=self.submit("change",content="change",variant_of=tid,edits=edits)
        with patch("runtime.execute.invoke",wraps=execute.invoke) as call:
            log=self.run_request(revised,decision())
            self.assertEqual(len(log),1)
            self.assertEqual([c.args[1]["x"] for c in call.call_args_list],[49])
        self.assertIn(ids[0],log[0].args[0]["target"]["affected"])
        self.assertNotIn(ids[-1],log[0].args[0]["target"]["affected"])
        self.assertEqual(log[0].args[0]["current"]["edits"],edits)
        rerun=self.submit("rerun",content="repeat",variant_of=tid)
        with patch("runtime.execute.invoke",wraps=execute.invoke) as call:
            self.run_request(rerun,decision())
            self.assertEqual([c.args[1]["x"] for c in call.call_args_list],[4,9,16,25,-1])
        self.assertEqual(len(self.client.get(self.url).json()["tasks"]),3)

    def test_disconnect_during_continuation_no_replay(self):
        _,tid,ids,_=self.seed("failed")
        req=self.submit("first-cont",resume_from=tid)
        with self.assertRaises(ConnectionError):
            self.run_request(req,decision(reference(ids[-1])),ConnectionError())
        self.record_disconnect(req)
        retry=self.submit("retry-cont",retry_message_id=req["message_id"])
        with patch("agent.research.run_batch") as run:
            self.run_request(retry,decision(25),decision(reference(ids[-1])),decision())
            run.assert_not_called()
        task, = self.client.get(self.url).json()["tasks"]
        self.assertEqual(len(task["steps"]),5)
        self.assertEqual(task["status"],"completed")

    def test_rename_before_resume_keeps_title(self):
        _,tid,_,_=self.seed("failed")
        self.client.post(self.url+"/tasks/"+tid+"/rename",json={"title":"用户命名"}).raise_for_status()
        req=self.submit("resume",resume_from=tid)
        answer=decision()
        answer.result_title="自动标题"
        answer.result_summary="新的摘要"
        self.run_request(req,decision(49),answer)
        task,=self.client.get(self.url).json()["tasks"]
        self.assert_chat_title("用户命名")
        self.assertEqual(task["result_title"],"用户命名")
        self.assertEqual(task["result_summary"],"新的摘要")

    def test_reject_repeated_work_across_continuation_batches(self):
        from runtime import execute
        _, tid, _, _ = self.seed("failed")
        req = self.submit("resume", resume_from=tid)
        with patch("runtime.execute.invoke", wraps=execute.invoke) as call:
            log = self.run_request(req, decision(49), decision(64), decision(49), decision())
            self.assertEqual([c.args[1]["x"] for c in call.call_args_list], [49, 64])
        self.assertFalse(log[-1].args[0]["executed"])

    def test_review_conflict_allows_direct_replanning(self):
        _, tid, _, _ = self.seed("failed")
        req = self.submit("resume", resume_from=tid)
        with self.assertLogs("agent.research", level="ERROR"):
            self.run_request(req, decision(-4), decision(-9), decision(25), decision(16))
        view = self.client.get(self.url).json()
        request = next(m["request"] for m in view["messages"] if m["id"] == req["message_id"])
        self.assertEqual(request["failures"][-1]["reason"], "decision")
        self.assertEqual(request["query"], "summary")
        task, = view["tasks"]
        self.assertEqual(task["status"], "failed")
        next_req = self.submit("again", resume_from=task["id"])
        self.run_request(next_req, decision(49), decision())
        final, = self.client.get(self.url).json()["tasks"]
        self.assertEqual(final["status"], "completed")
        self.assertEqual(len(final["steps"]), 5)

    def test_retry_explanation_after_failed_step(self):
        _, tid, ids, _ = self.seed("failed")
        req = self.submit("resume", resume_from=tid)
        with self.assertLogs("agent.research", level="ERROR"):
            self.run_request(req, decision(-4), ConnectionError())
        retry = self.submit("retry", retry_message_id=req["message_id"])
        self.assertEqual(retry["query"], "summary")
        answer = decision()
        answer.result_summary = "部分完成"
        with patch("agent.research.run_batch") as run:
            self.run_request(retry, answer)
            run.assert_not_called()
        view = self.client.get(self.url).json()
        task, = view["tasks"]
        self.assertEqual(task["status"], "failed")
        self.assertEqual(task["result_summary"], answer.result_summary)
        self.assertEqual(set(view["messages"][-1]["attachments"]), set(ids))

    def test_defaults_only_for_execution(self):
        from agent.information import operation_info
        tools = {"t": {"name": "test", "parameters": {"mode": {"default": "raw"}, "flag": {"default": True}}}}
        op = {"tool_id": "t", "parameters": {"flag": False}, "status": "completed"}
        from runtime.execute import execution_info
        self.assertNotIn("defaults", operation_info(op, tools))
        op["execution"] = execution_info(tools["t"], op["parameters"])
        tools["t"]["parameters"]["mode"]["default"] = "changed"
        self.assertEqual(operation_info(op, tools)["defaults"], {"mode": "raw"})

    def test_typed_continuation_links_previous_results(self):
        from runtime import execute
        _, tid, ids, _ = self.seed("failed")
        req = self.submit("followup", content="接着做完")
        old = decision(25)
        old.action = "continue"
        old.task_id = tid
        with patch("runtime.execute.invoke", wraps=execute.invoke) as call:
            log = self.run_request(req, old, decision(reference(ids[-1])), decision())
            self.assertEqual(call.call_count, 1)
        self.assertFalse(log[1].args[0]["executed"])
        view = self.client.get(self.url).json()
        task, = view["tasks"]
        self.assertEqual(task["stage_ids"], [tid, old.task_id])
        self.assertTrue(view["messages"][-2]["request"]["followup"])

    def test_bound_choice_runs_before_first_model_request_after_reopen(self):
        from runtime import execute
        req = self.submit("calculate", content="calculate")
        def choice(a,b):
            return {"ask": True, "question": "哪组参数？", "group": "pair",
                    "choices": [{"name": "A", "value": a}, {"name": "B", "value": b}]}
        start = decision(choice(4, 9))
        start.operations.extend(decision(choice(16, 25)).operations)
        start.action = "new"
        self.run_request(req, start)
        self.client = self.open()
        view = self.client.get(self.url).json()
        task, = view["tasks"]
        prompt, = view["prompts"][task["id"]]["missing"]
        self.assertEqual(prompt["choices"], ["A", "B"])
        fill = self.submit("fill", task_id=task["id"], answers={prompt["operation_id"]: {"x": "B"}})
        events = []
        invoke = execute.invoke
        def run(tool, params):
            events.append(params["x"])
            return invoke(tool, params)
        def finish(*args):
            events.append("summary")
            return decision()
        with patch("runtime.execute.invoke", side_effect=run), patch("llm.session.Session.decide", side_effect=finish):
            handle_message(None, "offline", self.root, self.chat["user_id"], self.cid,
                           **{k:v for k,v in fill.items() if k!="request_id"})
        self.assertEqual(events, [9, 25, "summary"])
        report = self.client.get(self.url+"/tasks/"+task["id"]).json()
        self.assertEqual([o["parameters"] for o in report["operations"]], [{"x":9},{"x":25}])
        self.assertTrue(all(o["execution"]["software"]["name"]=="Python" for o in report["operations"]))

    def test_clarification_choice_preserves_target_and_user_message(self):
        req = self.submit("ask", content="test")
        ask = decision()
        ask.action = "new"
        ask.message = "请选择"
        ask.clarification = ["A", "B"]
        self.run_request(req, ask)
        view = self.client.get(self.url).json()
        task, = view["tasks"]
        self.assertEqual(task["status"], "pending")
        self.assertEqual(view["messages"][0]["request"]["clarification"], ["A","B"])
        selected = self.submit("choose", content="B", clarification_id=req["message_id"])
        self.assertEqual(selected["task_id"], task["id"])
        log = self.run_request(selected, decision(25), decision())
        info = log[0].args[0]
        self.assertTrue(info["current"]["clarification_answer"])
        self.assertEqual(info["current"]["content"], "B")
        view = self.client.get(self.url).json()
        self.assertEqual([v["status"] for v in view["tasks"]], ["completed"])

    def test_optional_inspection_error_preserves_request(self):
        from llm.selection import Details
        mid, tid, ids, before = self.seed()
        req = self.submit("retry", retry_message_id=mid)
        inspect = decision()
        inspect.message = None
        inspect.task_complete = False
        inspect.more = Details(tools=[], objects=[ids[0]], resources=[], tasks=[])
        with patch("agent.information.describe", side_effect=BlockingIOError(11, "private path")):
            log = self.run_request(req, inspect, decision())
        self.assertIn("preview_unavailable", str(log[-1].args[0]))
        report = self.client.get(self.url+"/tasks/"+tid).json()
        request, = report["requests"]
        self.assertEqual(request["state"], "completed")
        error = request["failures"][-1]
        self.assertEqual((error["stage"],error["errno"],error["object_id"]), ("inspection",11,ids[0]))
        self.assertNotIn("private path", str(report))
        self.assertEqual([o["id"] for o in report["operations"]], [o["id"] for o in before])

    def test_retry_preserves_safe_diagnostics(self):
        req = self.submit("run", content="run")
        start = decision(25)
        start.action = "new"
        with self.assertRaises(ValueError):
            self.run_request(req, start, ValueError("private input"))
        self.record_disconnect(req)
        view = self.client.get(self.url).json()
        failure, = view["messages"][0]["request"]["failures"]
        self.assertEqual(failure["reason"], "parse")
        self.assertNotIn("private input", json.dumps(view))
        retry = self.submit("retry", retry_message_id=req["message_id"])
        with patch("agent.research.run_batch") as run:
            self.run_request(retry,decision())
            run.assert_not_called()
        report = self.client.get(self.url+"/tasks/"+retry["task_id"]+"?download=true").json()
        history, = report["requests"]
        self.assertEqual(history["retries"],1)
        self.assertEqual(history["state"],"completed")
        self.assertEqual(history["failures"], [failure])
        self.assertEqual(len(report["operations"]),1)

    def test_partial_parameters_wait_without_any_model_request(self):
        req = self.submit("two", content="two calculations")
        start = decision({"ask": True, "question": "First?"})
        start.operations.extend(decision({"ask": True, "question": "Second?"}).operations)
        start.action = "new"
        self.run_request(req, start)
        view = self.client.get(self.url).json()
        task, = view["tasks"]
        first, second = view["prompts"][task["id"]]["missing"]
        fill = self.submit("part", task_id=task["id"], answers={first["operation_id"]: {"x": 0}})
        with patch("agent.research.run_batch") as execute:
            self.assertEqual(self.run_request(fill), [])
            execute.assert_not_called()
        pending = self.client.get(self.url).json()["prompts"][task["id"]]["missing"]
        self.assertEqual(pending, [second])

    def test_bound_parameter_does_not_replay_existing_call(self):
        _,tid,_,_ = self.seed("failed")
        req = self.submit("resume", resume_from=tid)
        self.run_request(req, decision({"ask": True, "question": "Value?"}))
        view = self.client.get(self.url).json()
        key = req["task_id"]
        item, = view["prompts"][key]["missing"]
        fill = self.submit("fill", task_id=key, answers={item["operation_id"]: {"x":25}})
        with patch("agent.research.run_batch") as execute:
            log = self.run_request(fill, decision())
            execute.assert_not_called()
        self.assertFalse(log[0].args[0]["executed"])

    def test_variant_remaps_cross_batch_objects_and_only_reviews(self):
        _, tid, ids, old = self.seed("completed")
        with connect(self.root) as db:
            op = create_operation(db, tid, "sqrt", {"x": {"ref": ids[0]}})
            update_operation(db, tid, op["id"], status="completed")
        for change, expected in (({}, 5), ({old[0]["id"]: {"set": {"x": 81}}}, 2)):
            req = self.submit("new"+str(expected), variant_of=tid, edits=change)
            answer = decision()
            log = self.run_request(req, answer)
            self.assertEqual(len(log), 1)
            self.assertEqual(log[0].args[0]["query"], "summary")
            with connect(self.root) as db:
                plan = list_operations(db, req["task_id"])
                self.assertEqual(len(plan), expected)
                result = objects.list_objects(db, self.cid, req["task_id"])
                by_source = {o["properties"]["source"][0]: o for o in result}
                self.assertEqual(plan[-1]["parameters"]["x"], {"ref": by_source[plan[0]["id"]]["id"]})
                self.assertTrue(set(ids).isdisjoint(o["id"] for o in result))
                self.assertAlmostEqual(json.loads((self.folder/by_source[plan[-1]["id"]]["path"]).read_text()),
                                       3 if change else 2**0.5)
                self.assertEqual(list_operations(db,tid)[:4],old)

    def test_canceled_continues_saved_steps_before_model(self):
        _, tid, ids, before = self.seed("canceled")
        with connect(self.root) as db:
            op = create_operation(db, tid, "sqrt", {"x": {"ref": ids[-1]}})
            update_operation(db, tid, op["id"], status="canceled")
            create_operation(db, tid, "sqrt", {"x": {"ref": op["id"]}})
        req = self.submit("continue",resume_from=tid)
        log = self.run_request(req,decision())
        self.assertEqual(len(log),1)
        with connect(self.root) as db:
            steps = list_operations(db, req["task_id"])
            self.assertEqual([s["status"] for s in steps],["completed"]*2)
            self.assertEqual(steps[0]["parameters"]["x"]["ref"], ids[-1])
            self.assertEqual(steps[1]["parameters"]["x"]["ref"], steps[0]["id"])
            self.assertEqual(list_operations(db,tid)[:4],before)
