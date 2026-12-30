"""对话中的科研任务管理。"""

from .conversations import name_from_result
from .database import new_id, now


def create_task(db, conversation_id, message_ids=None, status="pending", *, summary=None, reply_language=None):
    """创建科研任务并关联任务相关消息。"""
    row = db.execute(
        """
        INSERT INTO tasks (
            id, conversation_id, status, created_at, summary, reply_language
        ) VALUES (?, ?, ?, ?, ?, ?)
        RETURNING *
        """,
        (new_id(), conversation_id, status, now(), summary, reply_language),
    ).fetchone()

    task = dict(row)

    if message_ids:
        add_task_messages(db, task, message_ids)

    return task


def add_task_messages(db, task, message_ids):
    """将任务相关消息关联到已有科研任务。"""
    if isinstance(message_ids, str):
        message_ids = [message_ids]

    db.executemany(
        """
        INSERT INTO task_messages (
            task_id, message_id
        ) VALUES (
            ?,
            (SELECT id FROM messages WHERE id = ? AND conversation_id = ?)
        )
        ON CONFLICT(task_id, message_id) DO NOTHING
        """,
        (
            (task["id"], message_id, task["conversation_id"])
            for message_id in message_ids
        ),
    )


def get_task(db, conversation_id, task_id):
    """获取当前对话中的指定科研任务。"""
    row = db.execute(
        """
        SELECT *
        FROM tasks
        WHERE conversation_id = ? AND id = ?
        """,
        (conversation_id, task_id),
    ).fetchone()

    return dict(row) if row is not None else None


def list_tasks(db, conversation_id, status=None, message_id=None):
    """获取当前对话中的科研任务，可按状态或关联消息查询。"""
    query = """
        SELECT *
        FROM tasks
        WHERE conversation_id = ?
    """

    parameters = [conversation_id]

    if status is not None:
        query += " AND status = ?"
        parameters.append(status)

    if message_id is not None:
        query += """
            AND id IN (
                SELECT task_id
                FROM task_messages
                WHERE message_id = ?
            )
        """
        parameters.append(message_id)

    query += " ORDER BY created_at, rowid"

    rows = db.execute(query, parameters)

    return [dict(row) for row in rows]


def update_task(db, conversation_id, task_id, status=None, *, summary=None, reply_language=None,
                result_title=None, result_summary=None):
    """任务目标与展示内容独立。首次命名后只有用户可以改名。"""
    cursor = db.execute(
        """
        UPDATE tasks
        SET status = COALESCE(?, status), summary = COALESCE(?, summary),
            reply_language = COALESCE(?, reply_language),
            result_title = COALESCE(result_title, ?), result_summary = COALESCE(?, result_summary)
        WHERE conversation_id = ? AND id = ?
        """,
        (status, summary, reply_language, result_title, result_summary, conversation_id, task_id),
    )

    if result_title and cursor.rowcount:
        name_from_result(db, conversation_id, result_title)
    return cursor.rowcount > 0


def remove_task(db, conversation_id, task_id):
    """删除已处理关联操作和科研产物的任务记录及其消息关联。"""
    row = db.execute(
        """
        DELETE FROM tasks
        WHERE conversation_id = ? AND id = ?
        RETURNING *
        """,
        (conversation_id, task_id),
    ).fetchone()

    return dict(row) if row is not None else None



def continuations(db, cid):
    """以已保存的续接请求关联各次执行。重试同一任务、改参和主动重跑均不合并。"""
    # 同一请求可在手动续接之后再修正一次。两段都保留，沿用原有链路和展示。
    parents = {}
    for tid, source, failed in db.execute("""
        SELECT t.id, source.id, failed.id FROM messages m
        JOIN tasks t ON t.id=json_extract(m.request,'$.target') AND t.conversation_id=m.conversation_id
        LEFT JOIN tasks failed ON failed.id=json_extract(m.request,'$.recovered_from')
             AND failed.conversation_id=m.conversation_id AND failed.rowid<t.rowid
        LEFT JOIN tasks source ON source.id=json_extract(m.request,'$.resume_from')
             AND source.conversation_id=m.conversation_id AND source.rowid<coalesce(failed.rowid,t.rowid)
        WHERE m.conversation_id=? AND m.role='user'
    """, (cid,)):
        if failed:
            parents[tid] = failed
        if source:
            parents[failed or tid] = source
    return parents


def task_chain(parents, tid):
    ids = [tid]
    while ids[-1] in parents:
        ids.append(parents[ids[-1]])
    return ids[::-1]
