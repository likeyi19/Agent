"""对话中的科学对象管理。"""

from .database import decode_json, encode_json, new_id, now


def _decode_object(row):
    """解析科学对象记录。"""
    if row is None:
        return None

    obj = dict(row)

    obj["properties"] = decode_json(obj["properties"])

    if "content" in obj:
        obj["content"] = decode_json(obj["content"])

    if obj.get("shared") is not None:
        obj["shared"] = bool(obj["shared"])

    return obj


def create_object(
    db,
    conversation_id,
    name,
    *,
    task_id=None,
    type=None,
    format=None,
    properties=None,
    path=None,
    content=None,
):
    """登记用户上传的科学对象或科研任务产生的结果。"""
    row = db.execute(
        """
        INSERT INTO objects (
            id, conversation_id, task_id, name, type, format,
            properties, path, content, created_at
        )
        SELECT :id, :conversation_id, :task_id, :name, :type, :format,
               :properties, :path, :content, :created_at
        WHERE :task_id IS NULL OR EXISTS (
            SELECT 1
            FROM tasks
            WHERE id = :task_id AND conversation_id = :conversation_id
        )
        RETURNING *
        """,
        {
            "id": new_id(),
            "conversation_id": conversation_id,
            "task_id": task_id,
            "name": name,
            "type": type,
            "format": format,
            "properties": encode_json(properties if properties is not None else {}),
            "path": str(path) if path is not None else None,
            "content": encode_json(content) if content is not None else None,
            "created_at": now(),
        },
    ).fetchone()

    if row is None:
        raise ValueError("Task not found in this conversation.")

    return _decode_object(row)


def list_objects(db, conversation_id, task_id=None):
    """获取当前对话的科学对象概览，可按来源任务查询。"""
    query = """
        SELECT id, task_id, name, type, format,
               properties, path, created_at
        FROM objects
        WHERE conversation_id = ?
    """

    parameters = [conversation_id]

    if task_id is not None:
        query += " AND task_id = ?"
        parameters.append(task_id)

    query += " ORDER BY created_at, rowid"

    rows = db.execute(query, parameters)

    return [_decode_object(row) for row in rows]


def load_objects(db, conversation_id, object_ids):
    """根据 ID 加载当前对话中的指定科学对象。"""
    if isinstance(object_ids, str):
        object_ids = [object_ids]

    if not object_ids:
        return {}

    placeholders = ", ".join("?" for _ in object_ids)

    rows = db.execute(
        f"""
        SELECT *
        FROM objects
        WHERE conversation_id = ?
          AND id IN ({placeholders})
        """,
        (conversation_id, *object_ids),
    )

    return {row["id"]: _decode_object(row) for row in rows}


def update_object(
    db,
    conversation_id,
    object_id,
    *,
    properties=None,
    replace_properties=False,
    **changes,
):
    """更新科学对象信息，支持增量补充或整体替换科研属性。"""
    fields = {
        "name": "name = ?",
        "type": "type = ?",
        "format": "format = ?",
        "path": "path = ?",
        "content": "content = ?",
        "shared": "shared = ?",
    }

    if changes.get("path") is not None:
        changes["path"] = str(changes["path"])

    if changes.get("content") is not None:
        changes["content"] = encode_json(changes["content"])

    assignments = [fields[name] for name in changes]
    parameters = list(changes.values())

    if replace_properties and properties is not None:
        assignments.append("properties = ?")
        parameters.append(encode_json(properties))

    elif properties:
        pairs = ", ".join("?, json(?)" for _ in properties)

        assignments.append(
            f"properties = json_set(properties, {pairs})"
        )

        for key, value in properties.items():
            parameters.extend(("$." + encode_json(key), encode_json(value)))

    if not assignments:
        return load_objects(db, conversation_id, object_id).get(object_id)

    row = db.execute(
        f"""
        UPDATE objects
        SET {", ".join(assignments)}
        WHERE conversation_id = ? AND id = ?
        RETURNING *
        """,
        (*parameters, conversation_id, object_id),
    ).fetchone()

    return _decode_object(row)


def remove_object(db, conversation_id, object_id):
    """删除科学对象记录，返回被删除的对象信息。"""
    row = db.execute(
        """
        DELETE FROM objects
        WHERE conversation_id = ? AND id = ?
        RETURNING *
        """,
        (conversation_id, object_id),
    ).fetchone()

    return _decode_object(row)


def unused_paths(db, conversation_id, paths):
    """取得当前对话中已经没有对象引用的文件路径。"""
    if not paths:
        return []

    rows = db.execute(
        """
        SELECT value
        FROM json_each(?)
        EXCEPT
        SELECT path
        FROM objects
        WHERE conversation_id = ?
        """,
        (encode_json(list(paths)), conversation_id),
    )

    return [row[0] for row in rows]