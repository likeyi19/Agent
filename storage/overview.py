"""按对话批量读取任务、操作概览和关联消息。"""

from .database import decode_json
from .tasks import list_tasks


def read_history(db, conversation_id, current_id=None):
    """读取已有任务、操作、任务相关消息及上一轮交流。"""
    tasks = {
        task["id"]: {
            **task,
            "messages": [],
            "operations": [],
        }
        for task in list_tasks(db, conversation_id)
    }

    for row in db.execute(
        """
        SELECT o.task_id, tools.name, o.status
        FROM operations o
        JOIN tasks t ON t.id = o.task_id
        JOIN tools ON tools.id = o.tool_id
        WHERE t.conversation_id = ?
        ORDER BY o.task_id, o.position, o.rowid
        """,
        (conversation_id,),
    ):
        tasks[row["task_id"]]["operations"].append([row["name"], row["status"]])

    messages = []
    rows = db.execute(
        """
        WITH previous AS (
            SELECT timestamp, rowid AS seq FROM messages
            WHERE conversation_id = ? AND role = 'user' AND id IS NOT ?
            ORDER BY timestamp DESC, rowid DESC LIMIT 1
        )
        SELECT m.id, m.role, m.content,
            json_group_array(tm.task_id) FILTER (WHERE tm.task_id IS NOT NULL) AS task_ids,
            (SELECT json_group_array(object_id) FROM (
                SELECT object_id FROM message_attachments
                WHERE message_id = m.id ORDER BY position
            )) AS attachments
        FROM messages m
        LEFT JOIN task_messages tm ON tm.message_id = m.id
        WHERE m.conversation_id = ? AND (
            m.id = ? OR tm.task_id IS NOT NULL OR
            (m.timestamp, m.rowid) >= (SELECT timestamp, seq FROM previous)
        )
        GROUP BY m.id
        ORDER BY m.timestamp, m.rowid
        """,
        (conversation_id, current_id, conversation_id, current_id),
    )
    for row in rows:
        message = dict(row)
        message["task_ids"] = decode_json(message["task_ids"])
        for task_id in message["task_ids"]:
            task = tasks[task_id]
            task["messages"].append(message["id"])
            # 旧任务首次被概览时沿用原需求，不额外调用模型补写。
            if not task["summary"] and message["role"] == "user":
                task["summary"] = message["content"]
        message["attachments"] = decode_json(message["attachments"])
        messages.append(message)

    return tasks, messages
