"""SQLite 存储层测试。每项测试使用独立的临时目录和数据库。"""

import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from storage import catalog, conversations, objects, operations, tasks, users
from storage.database import connect, initialize, new_id, now


class StorageTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        initialize(self.root)
        self.tool = {
            "id": new_id(), "name": "example.split", "summary": "拆分数据",
            "parameters": {"data": {"required": True}, "key": {"default": None}},
            "outputs": {"return": {"description": "分组数组"}},
        }
        with connect(self.root) as db:
            catalog.insert_tools(db, [self.tool])
            self.user = users.create_user(db, "researcher", "test-hash")
            self.uid = self.user["id"]
            self.chat = conversations.create_conversation(db, self.root, self.uid, "分析")
            self.cid = self.chat["id"]

    def other_chat(self, db):
        return conversations.create_conversation(db, self.root, self.uid, "另一对话")["id"]

    def test_initialize_and_rollback(self):
        initialize(self.root)
        with self.assertRaises(sqlite3.IntegrityError):
            with connect(self.root) as db:
                users.create_user(db, "temporary", "hash")
                users.create_user(db, "researcher", "duplicate")
        with connect(self.root) as db:
            self.assertEqual(db.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            self.assertEqual(users.get_user(db, self.uid), self.user)
            self.assertIsNone(users.get_user_by_username(db, "temporary"))
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_user_updates(self):
        with connect(self.root) as db:
            before = db.total_changes
            self.assertEqual(users.update_user(db, self.uid), self.user)
            self.assertEqual(db.total_changes, before)
            self.assertIsNone(users.update_user(db, new_id()))
            user = users.update_user(db, self.uid, username="new", email="a@example.org")
            self.assertEqual(user["email"], "a@example.org")
            user = users.update_user(db, self.uid, email=None, password_hash="changed")
            self.assertIsNone(user["email"])
            self.assertNotIn("password_hash", user)
            self.assertEqual(users.get_user_by_username(db, "new")["password_hash"], "changed")

    def test_conversation_scope_and_recency(self):
        with connect(self.root) as db:
            other = users.create_user(db, "other", "hash")["id"]
            self.assertIsNone(conversations.get_conversation(db, other, self.cid))
            self.assertIsNone(conversations.rename_conversation(db, other, self.cid, "改名"))
            self.assertEqual(conversations.list_conversations(db, other), [])
            directory = conversations.conversation_dir(self.root, self.chat)
            for child in ("uploads", "outputs"):
                self.assertTrue((directory / child).is_dir())
            self.other_chat(db)
            conversations.rename_conversation(db, self.uid, self.cid, "新标题")
            with patch("storage.conversations.now", return_value="2099-01-01T00:00:00.000Z"):
                conversations.append_message(db, self.cid, "user", "继续")
            self.assertEqual(conversations.list_conversations(db, self.uid)[0]["title"], "新标题")

    def test_attachment_order_and_pagination(self):
        with connect(self.root) as db:
            a = objects.create_object(db, self.cid, "A")["id"]
            b = objects.create_object(db, self.cid, "B")["id"]
            with patch("storage.conversations.now", return_value=now()):
                first = conversations.append_message(db, self.cid, "user", "单个", a)
                second = conversations.append_message(db, self.cid, "assistant", "多个", [b, a, b])
                third = conversations.append_message(db, self.cid, "user", "无附件")
            self.assertEqual(first["attachments"], [a])
            self.assertEqual(third["attachments"], [])
            self.assertEqual(conversations.read_messages(db, self.cid, 2), [second, third])
            self.assertEqual(conversations.read_messages(db, self.cid, 2, 1), [first, second])
            self.assertEqual(conversations.read_messages(db, self.cid, 0), [])

    def test_foreign_attachment_rolls_back_message(self):
        with connect(self.root) as db:
            other = self.other_chat(db)
            obj = objects.create_object(db, other, "other")
        with self.assertRaises(sqlite3.IntegrityError):
            with connect(self.root) as db:
                conversations.append_message(db, self.cid, "user", "错误附件", obj["id"])
        with connect(self.root) as db:
            self.assertEqual(conversations.read_messages(db, self.cid), [])

    def test_task_messages_filter_before_pagination(self):
        with connect(self.root) as db:
            obj = objects.create_object(db, self.cid, "A")
            a = conversations.append_message(db, self.cid, "user", "开始", obj["id"])
            t = tasks.create_task(db, self.cid, a["id"], status="pending", summary="原需求")
            other = tasks.create_task(db, self.cid, a["id"], status="completed")
            conversations.append_message(db, self.cid, "assistant", "请补充")
            b = conversations.append_message(db, self.cid, "user", "补充")
            tasks.add_task_messages(db, t, [b["id"], a["id"]])
            conversations.append_message(db, self.cid, "user", "无关消息")
            self.assertEqual(tasks.list_tasks(db, self.cid, "pending", a["id"]), [t])
            self.assertEqual(conversations.read_messages(db, self.cid, task_id=t["id"]), [a, b])
            self.assertEqual(conversations.read_messages(db, self.cid, 1, 1, task_id=t["id"]), [a])
            self.assertEqual(conversations.read_messages(db, self.cid, task_id=other["id"]), [a])
            self.assertEqual(conversations.read_messages(db, self.other_chat(db), task_id=t["id"]), [])
            self.assertEqual(conversations.read_messages(db, self.cid, task_id=new_id()), [])
            self.assertEqual(len(conversations.read_messages(db, self.cid)), 4)
            tasks.update_task(db, self.cid, t["id"], summary="补充后的需求")
            self.assertEqual(tasks.get_task(db, self.cid, t["id"])["status"], "pending")
            tasks.update_task(db, self.cid, t["id"], "completed")
            self.assertEqual(tasks.get_task(db, self.cid, t["id"])["summary"], "补充后的需求")

    def test_catalog_overview_and_detail(self):
        resource = {
            "id": new_id(), "type": "references", "format": "tsv", "summary": "参考",
            "source": {"kind": "local"}, "properties": {"organisms": [{"taxon_id": 9606}]},
            "path": "references/example.tsv",
        }
        with connect(self.root) as db:
            catalog.insert_resources(db, [resource])
            self.assertEqual(set(catalog.list_tools(db)[0]), {"id", "name", "summary"})
            self.assertNotIn("properties", catalog.list_resources(db)[0])
            tid, rid = self.tool["id"], resource["id"]
            self.assertEqual(catalog.load_tools(db, tid), {tid: self.tool})
            for ids in ([rid], {rid, new_id()}):
                self.assertEqual(catalog.load_resources(db, ids), {rid: dict(resource, object_id=None)})
            self.assertEqual(catalog.load_tools(db, []), {})

    def test_object_properties_and_content(self):
        with connect(self.root) as db:
            obj = objects.create_object(db, self.cid, "A", properties={"n": 7, "meta": {"x": 1}})
            props = {"meta": {"y": 2}, "ok": False, "value": None, "keys": ["a", "b"]}
            result = objects.update_object(db, self.cid, obj["id"], properties=props,
                                           shared=False, content=0)
            self.assertEqual(result["properties"], {"n": 7, **props})
            self.assertIs(result["properties"]["ok"], False)
            self.assertIs(result["shared"], False)
            self.assertIs(type(result["content"]), int)
            self.assertNotIn("content", objects.list_objects(db, self.cid)[0])
            self.assertEqual(objects.load_objects(db, self.cid, [obj["id"]])[obj["id"]], result)
            self.assertEqual(objects.load_objects(db, self.other_chat(db), obj["id"]), {})
            props = {"zero": 0, "score": 0.5, "label": "0", "active": True}
            for expected in (props, {}):
                replaced = objects.update_object(db, self.cid, obj["id"], properties=expected,
                                                 replace_properties=True)
                self.assertEqual(replaced["properties"], expected)
                for key, value in expected.items():
                    self.assertIs(type(replaced["properties"][key]), type(value))
                self.assertEqual(objects.load_objects(db, self.cid, obj["id"])[obj["id"]], replaced)

    def test_object_task_scope(self):
        with connect(self.root) as db:
            other = self.other_chat(db)
            tid = tasks.create_task(db, self.cid)["id"]
            upload = objects.create_object(db, self.cid, "upload")
            self.assertIsNone(upload["task_id"])
            for invalid in (tid, new_id()):
                with self.assertRaises(ValueError):
                    objects.create_object(db, other, "wrong", task_id=invalid)
            self.assertEqual(objects.list_objects(db, other), [])
            result = objects.create_object(db, self.cid, "result", task_id=tid)
            self.assertEqual(result["task_id"], tid)
            self.assertEqual(objects.list_objects(db, other, tid), [])
            self.assertEqual(objects.list_objects(db, self.cid, new_id()), [])
            self.assertEqual([o["id"] for o in objects.list_objects(db, self.cid)],
                             [upload["id"], result["id"]])
            self.assertEqual([o["id"] for o in objects.list_objects(db, self.cid, tid)],
                             [result["id"]])

    def test_update_and_reuse_task_result(self):
        with connect(self.root) as db:
            tid = tasks.create_task(db, self.cid)["id"]
            initial = objects.create_object(db, self.cid, "summary", task_id=tid,
                                            content=[1], properties={"count": 1})
            oid = initial["id"]
            updated = objects.update_object(db, self.cid, oid, content=[1, 2],
                                            properties={"count": 2})
            self.assertEqual(updated["id"], oid)
            self.assertEqual(updated["task_id"], tid)
            self.assertEqual(updated["content"], [1, 2])
            self.assertEqual(updated["properties"], {"count": 2})
            msg = conversations.append_message(db, self.cid, "user", "继续", oid)
            next_tid = tasks.create_task(db, self.cid, msg["id"])["id"]
            args = {"data": {"ref": oid}}
            op = operations.create_operation(db, next_tid, self.tool["id"], args)
            self.assertEqual(operations.get_operation(db, next_tid, op["id"])["parameters"], args)
            new = objects.create_object(db, self.cid, "summary", task_id=next_tid, content=[2])
            self.assertNotEqual(new["id"], oid)
            self.assertEqual(objects.load_objects(db, self.cid, [oid, new["id"]]),
                             {oid: updated, new["id"]: new})
            for task_id, expected in ((tid, oid), (next_tid, new["id"])):
                self.assertEqual([o["id"] for o in objects.list_objects(db, self.cid, task_id)],
                                 [expected])

    def test_scoped_updates_and_json_cost(self):
        with connect(self.root) as db:
            other = self.other_chat(db)
            tid = tasks.create_task(db, self.cid)["id"]
            wrong = tasks.create_task(db, other)["id"]
            oid = operations.create_operation(db, tid, self.tool["id"])["id"]
            sql = []
            db.set_trace_callback(sql.append)
            params = {"items": [{"ref": oid, "key": 0}, {"ref": oid, "field": "X"},
                                {"ref": oid, "key": 0}],
                      "flag": False, "count": 0, "null": None, "empty": {}}
            with patch.object(operations, "encode_json", wraps=operations.encode_json) as encode, \
                    patch.object(operations, "decode_json", wraps=operations.decode_json) as decode:
                self.assertIs(operations.update_operation(db, tid, oid), False)
                self.assertEqual(sql, [])
                self.assertIs(tasks.update_task(db, other, tid, "failed"), False)
                self.assertIs(tasks.update_task(db, self.cid, new_id(), "failed"), False)
                self.assertIs(operations.update_operation(db, wrong, oid, status="failed"), False)
                self.assertIs(operations.update_operation(db, tid, new_id(), status="failed"), False)
                self.assertIs(tasks.update_task(db, self.cid, tid, "running"), True)
                self.assertIs(operations.update_operation(db, tid, oid, status="running",
                                                          started_at=now()), True)
                self.assertIs(operations.update_operation(db, tid, oid, status="failed",
                                                          completed_at=now(), error="bad"), True)
                encode.assert_not_called()
                self.assertIs(operations.update_operation(db, tid, oid, parameters=params), True)
                encode.assert_called_once_with(params)
                decode.assert_not_called()
            updates = [s for s in sql if s.strip().startswith("UPDATE")]
            self.assertEqual(len(updates), 8)
            self.assertFalse(any("SELECT" in s or "RETURNING" in s for s in sql))
            self.assertTrue(db.in_transaction)
        with connect(self.root) as db:
            self.assertEqual(operations.get_operation(db, tid, oid)["parameters"], params)
            self.assertEqual(tasks.get_task(db, self.cid, tid)["status"], "running")

    def test_update_rollback(self):
        with connect(self.root) as db:
            task = tasks.create_task(db, self.cid)
            op = operations.create_operation(db, task["id"], self.tool["id"])
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            with connect(self.root) as db:
                tasks.update_task(db, self.cid, task["id"], "running")
                operations.update_operation(db, task["id"], op["id"], status="running",
                                            parameters={"ref": new_id()})
                raise RuntimeError("rollback")
        with connect(self.root) as db:
            self.assertEqual(tasks.get_task(db, self.cid, task["id"]), task)
            self.assertEqual(operations.get_operation(db, task["id"], op["id"]), op)

    def test_operation_references_and_result_after_failure(self):
        with connect(self.root) as db:
            source = objects.create_object(db, self.cid, "input", path=Path("uploads/a.h5ad"))
            msg = conversations.append_message(db, self.cid, "user", "拆分", source["id"])
            tid = tasks.create_task(db, self.cid, msg["id"])["id"]
            tool = self.tool["id"]
            first = operations.create_operation(db, tid, tool, {"data": {"ref": source["id"]}})
            ref = {"ref": first["id"], "key": 0}
            second = operations.create_operation(db, tid, tool, {"data": ref, "key": None})
            self.assertEqual([first["position"], second["position"]], [0, 1])
            self.assertEqual(operations.list_operations(db, tid, "pending"), [first, second])
            operations.update_operation(db, tid, first["id"], status="completed", completed_at=now())
            self.assertEqual(objects.list_objects(db, self.cid, tid), [])
            result = objects.create_object(db, self.cid, "checkpoint", task_id=tid, content=[1])
            args = {"data": ref, "flag": False, "count": 0}
            operations.update_operation(db, tid, second["id"], parameters=args,
                                        status="running", started_at=now())

        with connect(self.root) as db:
            operations.update_operation(db, tid, second["id"], status="failed",
                                        error="test failure", completed_at=now())
            tasks.update_task(db, self.cid, tid, "failed")

        with connect(self.root) as db:
            failed = operations.get_operation(db, tid, second["id"])
            self.assertEqual(failed["parameters"], args)
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(tasks.get_task(db, self.cid, tid)["status"], "failed")
            self.assertEqual(objects.load_objects(db, self.cid, result["id"]), {result["id"]: result})
            self.assertEqual(len(objects.list_objects(db, self.cid)), 2)

    def test_deletion_relationships(self):
        with connect(self.root) as db:
            tid = tasks.create_task(db, self.cid)["id"]
            op = operations.create_operation(db, tid, self.tool["id"])
            result = objects.create_object(db, self.cid, "result", task_id=tid)
            oid = result["id"]
            msg = conversations.append_message(db, self.cid, "assistant", "结果", oid)
            resource = {
                "id": new_id(), "type": "table", "format": "tsv", "summary": "共享",
                "source": {}, "properties": {}, "path": "shared.tsv", "object_id": oid,
            }
            catalog.insert_resources(db, [resource])
            with self.assertRaises(sqlite3.IntegrityError):
                tasks.remove_task(db, self.cid, tid)
            self.assertEqual(operations.remove_operation(db, tid, op["id"]), op)
            self.assertEqual(objects.load_objects(db, self.cid, oid), {oid: result})
            with self.assertRaises(sqlite3.IntegrityError):
                tasks.remove_task(db, self.cid, tid)
            self.assertEqual(objects.remove_object(db, self.cid, oid), result)
            self.assertEqual(conversations.read_messages(db, self.cid), [dict(msg, attachments=[])])
            self.assertIsNone(catalog.load_resources(db, resource["id"])[resource["id"]]["object_id"])
            self.assertEqual(tasks.remove_task(db, self.cid, tid)["id"], tid)

    def test_remove_task_keeps_message(self):
        with connect(self.root) as db:
            msg = conversations.append_message(db, self.cid, "user", "取消")
            tid = tasks.create_task(db, self.cid, msg["id"])["id"]
            op = operations.create_operation(db, tid, self.tool["id"])
            operations.remove_operation(db, tid, op["id"])
            tasks.remove_task(db, self.cid, tid)
            self.assertEqual(tasks.list_tasks(db, self.cid, message_id=msg["id"]), [])
            self.assertEqual(conversations.read_messages(db, self.cid), [msg])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM task_messages").fetchone()[0], 0)

    def test_independent_writers(self):
        def append(index):
            with connect(self.root) as db:
                conversations.append_message(db, self.cid, "user", str(index))

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(append, range(6)))
        with connect(self.root) as db:
            messages = conversations.read_messages(db, self.cid)
            self.assertCountEqual([m["content"] for m in messages], [str(i) for i in range(6)])


if __name__ == "__main__":
    unittest.main()
