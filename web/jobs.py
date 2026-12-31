"""Only live request handles belong here. Task, operation and result state stays in SQLite."""
import json
import multiprocessing
import os
import signal
from threading import Thread

from fastapi import HTTPException

from storage import conversations, tasks
from storage.database import connect, encode_json, now
from .worker import run, exclusive


def restore_progress(db, cid, req):
    """v7 把执行中断和只读问答都记为 ask。仅识别服务端生成的旧占位回复。"""
    if req.get("state") != "failed" or req.get("query") != "ask" or not req.get("reply"):
        return
    row = db.execute("""SELECT t.reply_language,m.content FROM tasks t
                        JOIN task_messages tm ON t.id=tm.task_id JOIN messages m ON m.id=tm.message_id
                        WHERE t.conversation_id=? AND t.id=? AND t.status='pending'
                        AND m.id=? AND m.role='assistant'
                        AND EXISTS (SELECT 1 FROM operations WHERE task_id=t.id AND status='completed')""",
                     (cid, req.get("target"), req["reply"])).fetchone()
    if row:
        from agent.notices import notice
        lang, text = row
        prefix = notice(lang, "incomplete")
        if text in (prefix, prefix + " " + notice(lang, "saved")):
            req.pop("query")
            req["progress_reply"] = req.pop("reply")


def reserve(db, cid, body, effort):
    """Commit a user message before launch. Resubmitting an HTTP request is idempotent."""
    rid = body["request_id"]
    if db.execute("""SELECT 1 FROM messages m, json_each(m.request,'$.ids') a
                     WHERE m.conversation_id=? AND a.value=?""", (cid, rid)).fetchone():
        return None
    target, answers = body.get("task_id"), body.get("answers")
    retry = body.get("retry_message_id")
    if retry:
        row = db.execute("""SELECT id,content,request FROM messages WHERE conversation_id=? AND role='user'
                            ORDER BY timestamp DESC,rowid DESC LIMIT 1""", (cid,)).fetchone()
        if not row or row["id"] != retry:
            raise HTTPException(409, "Refresh the conversation")
        req = json.loads(row["request"] or "{}")
        if not req:
            # An old server may have stored only the user message. Never replay linked work.
            last = db.execute("""SELECT id FROM messages WHERE conversation_id=?
                                 ORDER BY timestamp DESC,rowid DESC LIMIT 1""", (cid,)).fetchone()
            if last["id"] != retry or db.execute("SELECT 1 FROM task_messages WHERE message_id=?", (retry,)).fetchone():
                raise HTTPException(409, "Refresh the conversation")
        elif body.get("regenerate"):
            if req["state"] != "completed":
                raise HTTPException(409, "Refresh the conversation")
            req["query"] = "ask"
        elif req["state"] == "completed":
            raise HTTPException(409, "Refresh the conversation")
        restore_progress(db, cid, req)
        target = req.get("target")
        if target and not req.get("query"):
            status = db.execute("SELECT status FROM tasks WHERE conversation_id=? AND id=?", (cid,target)).fetchone()
            if not status or status[0] != "pending":
                raise HTTPException(409, "Use the task controls")
        answers = json.loads(row["content"]) if req.get("parameters") else None
        mid = retry
    else:
        content, files = body.get("content",""), body.get("attachments",[])
        source = body.get("resume_from")
        variant = body.get("variant_of")
        question = body.get("clarification_id")
        if question:
            row = db.execute("""SELECT m.request,t.id,t.conversation_id FROM messages m
                                JOIN tasks t ON t.id=json_extract(m.request,'$.target')
                                AND t.conversation_id=m.conversation_id
                                WHERE m.conversation_id=? AND m.id=? AND m.role='user'
                                AND t.status='pending'""", (cid, question)).fetchone()
            if (not row or content not in (json.loads(row["request"]).get("clarification") or [])
                    or source or variant or target or answers is not None):
                raise HTTPException(409, "Refresh the conversation")
            target = row["id"]
        if variant:
            previous = tasks.get_task(db, cid, variant)
            if not previous or source or target or answers is not None or previous["status"] == "running":
                raise HTTPException(409, "Refresh the conversation")
            edits = body.get("edits") or {}
            if edits:
                chain = tasks.task_chain(tasks.continuations(db, cid), variant)
                known = {r[0] for r in db.execute("SELECT id FROM operations WHERE task_id IN (SELECT value FROM json_each(?))",
                                                  (encode_json(chain),))}
                if not isinstance(edits, dict) or not edits.keys() <= known:
                    raise HTTPException(400, "Invalid edits")
        if source:
            previous = tasks.get_task(db, cid, source)
            if (not previous or previous["status"] not in ("failed", "pending", "canceled")
                    or source in tasks.continuations(db, cid).values() or target or answers is not None):
                raise HTTPException(409, "Refresh the conversation")
        if target and not question and not db.execute("SELECT 1 FROM tasks WHERE conversation_id=? AND id=?", (cid,target)).fetchone():
            raise HTTPException(404, "Task not found")
        if any(not db.execute("SELECT 1 FROM objects WHERE conversation_id=? AND id=?", (cid,key)).fetchone()
               for key in files):
            raise HTTPException(404, "Attachment not found")
        if answers is not None and (content.strip() or files):
            content += "\n" + encode_json(dict(task_id=target,answers=answers))
            answers = target = None
        req = dict(target=target, parameters=answers is not None,
                   query="ask" if target and answers is None else None)
        if answers is not None:
            req["submission"] = True
        if source:
            # 续接是操作，不伪造用户指令。保留请求记录以便断线恢复。
            content = ""
        mid = conversations.append_message(db,cid,"user",encode_json(answers) if answers is not None else content,files)["id"]
        if question:
            tasks.add_task_messages(db, row, mid)
            req.update(query=None, followup=True, clarification_id=question)
        if variant:
            target = tasks.create_task(db, cid, mid, summary=previous["summary"],
                                       reply_language=previous["reply_language"])["id"]
            req.update(target=target, variant_of=variant, edits=edits)
        if source:
            # 函数失败的原任务保持原状。继续时只关联已有成果，不复制原操作。
            if previous["status"] == "pending":
                target = source
                tasks.add_task_messages(db, previous, mid)
            else:
                target = tasks.create_task(db, cid, mid, summary=previous["summary"],
                                           reply_language=previous["reply_language"])["id"]
            req.update(target=target, resume_from=source)
    req.update(state="running",error=None,profile=body["profile_id"],effort=effort)
    req.setdefault("ids",[]).append(rid)
    db.execute("UPDATE messages SET request=? WHERE id=?", (encode_json(req),mid))
    return dict(message_id=mid,request_id=rid,task_id=target,answers=answers,query=req.get("query"),
                resume_from=req.get("resume_from"))


def detached_worker(root, chat):
    """A child can outlive a Web restart. Never launch another job over its lock."""
    try:
        with exclusive(conversations.conversation_dir(root,chat)):
            return False
    except BlockingIOError:
        return True


def current_task(db, cid, after):
    row = db.execute("""
        SELECT t.id FROM tasks t WHERE t.conversation_id=? AND
        (t.rowid>? OR EXISTS (
          SELECT 1 FROM task_messages tm JOIN messages m ON m.id=tm.message_id
          WHERE t.id=tm.task_id AND m.rowid>?))
        ORDER BY t.rowid DESC LIMIT 1
    """, (cid, *after)).fetchone()
    return row[0] if row else None


class Job:
    def __init__(self, root, chat, body, model, *, api_key=None):
        self.root, self.cid = root, chat["id"]
        self.running = True
        self.cancelled = self.ready = False
        self.error = None
        self.id = body["request_id"]
        self.message_id = body.get("message_id") if not ("native" in body or "tool_id" in body) else None
        with connect(root) as db:
            self.after = tuple(db.execute(
                "SELECT coalesce((SELECT max(rowid) FROM tasks),0), coalesce(max(rowid),0) FROM messages"
            ).fetchone())
            if self.message_id:
                self.after = (self.after[0],db.execute("SELECT rowid-1 FROM messages WHERE id=?",
                                                       (self.message_id,)).fetchone()[0])
        ctx = multiprocessing.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=run, args=(root, chat, body, model, writer, api_key))
        self.process.start()
        writer.close()
        Thread(target=self.wait, args=(reader,), daemon=True).start()

    def wait(self, reader):
        diagnostic = {}
        try:
            with reader:
                while True:
                    event, value = reader.recv()
                    if event == "diagnostic":
                        diagnostic = value
                    elif event == "progress":
                        self.progress = value
                    elif event == "ready":
                        self.ready = True
                        if self.cancelled:
                            self.cancel()
                    else:
                        self.error = value
        except EOFError:
            pass
        self.process.join()
        try:
            if self.process.exitcode and not self.cancelled:
                self.error = f"Worker exited ({self.process.exitcode})"
            if self.error or self.cancelled:
                with connect(self.root) as db:
                    tid = current_task(db, self.cid, self.after)
                    if self.message_id:
                        request = db.execute("SELECT request FROM messages WHERE id=?", (self.message_id,)).fetchone()
                        if not request or json.loads(request[0])["state"] != "running":
                            return
                        if self.cancelled:
                            conversations.update_request(db, self.cid, self.message_id, state="canceled", error=None)
                        else:
                            code = self.error.split(":", 1)[0]
                            conversations.record_failure(db, self.cid, self.message_id,
                                                         code if code.isidentifier() else "WorkerError", "worker", **diagnostic)
                        if json.loads(request[0]).get("query"):
                            return
                    status = "canceled" if self.cancelled else "failed"
                    db.execute("""UPDATE operations SET status=?,completed_at=?,error=?
                                  WHERE task_id=? AND status='running'""",
                               (status, now(), self.error, tid))
                    db.execute("""UPDATE tasks SET status=? WHERE id=? AND
                               (status='running' OR (? AND status='pending'))""",
                               (status, tid, self.cancelled))
        finally:
            self.running = False
            self.process.close()

    def cancel(self):
        if not self.running:
            return
        self.cancelled = True
        if self.ready and self.process.is_alive():
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
