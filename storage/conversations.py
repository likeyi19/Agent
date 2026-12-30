"""用户对话、工作目录及消息管理。"""

from .database import decode_json, encode_json, new_id, now


def conversation_dir(data_root, conversation):
    """获取对话工作目录。"""
    return (
        data_root
        / "workspaces"
        / conversation["user_id"]
        / "conversations"
        / conversation["id"]
    )


def create_conversation(db, data_root, user_id, title, workspace="research"):
    """创建对话及其工作目录。"""
    row = db.execute(
        """
        INSERT INTO conversations (
            id, user_id, title, created_at, workspace
        ) VALUES (?, ?, ?, ?, ?)
        RETURNING *
        """,
        (new_id(), user_id, title, now(), workspace),
    ).fetchone()

    conversation = dict(row)

    directory = conversation_dir(data_root, conversation)

    directory.mkdir(parents=True)
    (directory / "uploads").mkdir()
    (directory / "outputs").mkdir()

    return conversation


def get_conversation(db, user_id, conversation_id):
    """获取当前用户的指定对话。"""
    row = db.execute(
        """
        SELECT *
        FROM conversations
        WHERE user_id = ? AND id = ?
        """,
        (user_id, conversation_id),
    ).fetchone()

    return dict(row) if row is not None else None


def list_conversations(db, user_id):
    """获取当前用户的全部对话，按最近活动时间倒序排列。"""
    rows = db.execute(
        """
        SELECT c.*
        FROM conversations AS c
        WHERE c.user_id = ?
        ORDER BY MAX(
            COALESCE((SELECT MAX(timestamp) FROM messages WHERE conversation_id=c.id), c.created_at),
            COALESCE((SELECT MAX(created_at) FROM tasks WHERE conversation_id=c.id), c.created_at)
        ) DESC, c.rowid DESC
        """,
        (user_id,),
    )

    return [dict(row) for row in rows]


def name_from_result(db, conversation_id, title):
    """仅用首次保存的结果标题填充未命名的科研对话。"""
    return db.execute(
        "UPDATE conversations SET title=? WHERE id=? AND workspace='research' AND title=''",
        (title, conversation_id),
    ).rowcount > 0


def rename_conversation(db, user_id, conversation_id, title):
    """修改当前用户的对话标题。"""
    row = db.execute(
        """
        UPDATE conversations
        SET title = ?
        WHERE user_id = ? AND id = ?
        RETURNING *
        """,
        (title, user_id, conversation_id),
    ).fetchone()

    return dict(row) if row is not None else None


def append_message(db, conversation_id, role, content, attachments=None, *, downloads=(), display=()):
    """添加用户或助手的实际消息及附件。"""
    row = db.execute(
        """
        INSERT INTO messages (
            id, conversation_id, role, content, timestamp
        ) VALUES (?, ?, ?, ?, ?)
        RETURNING *
        """,
        (new_id(), conversation_id, role, content, now()),
    ).fetchone()

    if isinstance(attachments, str):
        attachments = [attachments]

    message = dict(row)
    message.pop("request", None)
    message["attachments"] = attachments if attachments is not None else []

    if attachments:
        db.executemany(
            """
            INSERT INTO message_attachments (
                message_id, object_id, position
            ) VALUES (
                ?,
                (SELECT id FROM objects WHERE id = ? AND conversation_id = ?),
                ?
            )
            """,
            (
                (message["id"], object_id, conversation_id, position)
                for position, object_id in enumerate(attachments)
            ),
        )

    if downloads or display:
        positions = {key: i for i, key in enumerate(message["attachments"])}
        for kind, choices in (("downloads", downloads), ("display", display)):
            selected = [key for key in dict.fromkeys(choices) if key in positions]
            if selected:
                message[kind] = selected
                db.executemany(
                    "INSERT INTO message_presentation (message_id, position, kind, rank) VALUES (?, ?, ?, ?)",
                    ((message["id"], positions[key], kind, i) for i, key in enumerate(selected)),
                )
    return message


def read_messages(db, conversation_id, limit=None, offset=0, *, task_id=None):
    """可按任务筛选消息，从最新消息分页，按时间正序返回。"""
    query = """
        SELECT m.*,
            (
                SELECT json_group_array(object_id)
                FROM (
                    SELECT object_id
                    FROM message_attachments
                    WHERE message_id = m.id
                    ORDER BY position
                )
            ) AS attachments,
            (SELECT json_group_array(json_array(kind, object_id)) FROM (
                SELECT p.kind, a.object_id
                FROM message_presentation p
                JOIN message_attachments a USING (message_id, position)
                WHERE p.message_id = m.id ORDER BY p.kind, p.rank
            )) AS presentation
        FROM messages AS m
        WHERE m.conversation_id = ?
    """
    params = [conversation_id]

    if task_id is not None:
        query += """
            AND m.id IN (
                SELECT message_id FROM task_messages WHERE task_id = ?
            )
        """
        params.append(task_id)

    query += " ORDER BY m.timestamp DESC, m.rowid DESC LIMIT ? OFFSET ?"
    params.extend((-1 if limit is None else limit, offset))

    messages = []
    for row in db.execute(query, params):
        message = dict(row)
        request = decode_json(message.pop("request", None))
        if request:
            message["request"] = request
        message["attachments"] = decode_json(message["attachments"])
        for kind, key in decode_json(message.pop("presentation")):
            message.setdefault(kind, []).append(key)
        messages.append(message)

    messages.reverse()
    return messages


def update_request(db, cid, mid, **changes):
    """Only Web requests carry state. Keep transport metadata out of model history."""
    db.execute("""UPDATE messages SET request=json_patch(request, ?)
                  WHERE conversation_id=? AND id=? AND request IS NOT NULL""",
               (encode_json(changes), cid, mid))


def record_failure(db, cid, mid, code, stage, **details):
    """只在异常时追加诊断，不记录原始请求、服务响应或密钥。"""
    event = {"time": now(), "type": code, "stage": stage, **details}
    changes = {} if details.get("optional") else {"state": "failed", "error": code}
    db.execute("""UPDATE messages SET request=json_set(json_patch(request, ?),
                  '$.failures',json_insert(coalesce(json_extract(request,'$.failures'),'[]'),'$[#]',json(?)))
                  WHERE id=? AND conversation_id=? AND request IS NOT NULL""",
               (encode_json(changes), encode_json(event), mid, cid))


def delete_conversation(db, user_id, cid):
    """删除当前用户的对话。已独立分享的资源保留，解除对象关联。"""
    if not get_conversation(db, user_id, cid):
        return False
    db.execute("DELETE FROM operations WHERE task_id IN (SELECT id FROM tasks WHERE conversation_id=?)", (cid,))
    for table in ("objects", "tasks", "messages"):
        db.execute(f"DELETE FROM {table} WHERE conversation_id=?", (cid,))
    db.execute("DELETE FROM conversations WHERE user_id=? AND id=?", (user_id, cid))
    return True
