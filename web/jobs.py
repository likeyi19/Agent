"""Only live request handles belong here. Task, operation and result state stays in SQLite."""
import multiprocessing
import os
import signal
from threading import Thread

from storage.database import connect, now
from .worker import run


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
        # 只读提问失败时尚未关联消息。仅保留本次指定的目标，补参不适用。
        self.query_task_id = body.get("task_id") if body.get("answers") is None else None
        with connect(root) as db:
            self.after = tuple(db.execute(
                "SELECT coalesce((SELECT max(rowid) FROM tasks),0), coalesce(max(rowid),0) FROM messages"
            ).fetchone())
        ctx = multiprocessing.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=run, args=(root, chat, body, model, writer, api_key))
        self.process.start()
        writer.close()
        Thread(target=self.wait, args=(reader,), daemon=True).start()

    def wait(self, reader):
        try:
            with reader:
                while True:
                    event, value = reader.recv()
                    if event == "ready":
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
