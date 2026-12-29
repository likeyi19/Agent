"""对话中的科研任务管理。"""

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


def update_task(db, conversation_id, task_id, status=None, *, summary=None, reply_language=None):
    """只更新本次给出的状态、概览和回复语言。"""
    cursor = db.execute(
        """
        UPDATE tasks
        SET status = COALESCE(?, status), summary = COALESCE(?, summary),
            reply_language = COALESCE(?, reply_language)
        WHERE conversation_id = ? AND id = ?
        """,
        (status, summary, reply_language, conversation_id, task_id),
    )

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
