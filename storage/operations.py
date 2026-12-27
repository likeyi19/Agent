"""科研操作管理。"""

from .database import decode_json, encode_json, new_id


def _decode_operation(row):
    """解析科研操作记录。"""
    if row is None:
        return None

    operation = dict(row)
    operation["parameters"] = decode_json(operation["parameters"])

    return operation


def create_operation(db, task_id, tool_id, parameters=None, position=None):
    """创建科研操作，未指定位置时追加到任务末尾。"""
    row = db.execute(
        """
        INSERT INTO operations (
            id, task_id, tool_id, position, parameters
        ) VALUES (
            :id,
            :task_id,
            :tool_id,
            COALESCE(
                :position,
                (
                    SELECT COALESCE(MAX(position), -1) + 1
                    FROM operations
                    WHERE task_id = :task_id
                )
            ),
            :parameters
        )
        RETURNING *
        """,
        {
            "id": new_id(),
            "task_id": task_id,
            "tool_id": tool_id,
            "position": position,
            "parameters": encode_json(parameters if parameters is not None else {}),
        },
    ).fetchone()

    return _decode_operation(row)


def get_operation(db, task_id, operation_id):
    """获取任务中的指定科研操作。"""
    row = db.execute(
        """
        SELECT *
        FROM operations
        WHERE task_id = ? AND id = ?
        """,
        (task_id, operation_id),
    ).fetchone()

    return _decode_operation(row)


def list_operations(db, task_id, status=None):
    """按执行顺序获取任务中的科研操作，可按状态查询。"""
    query = """
        SELECT *
        FROM operations
        WHERE task_id = ?
    """

    parameters = [task_id]

    if status is not None:
        query += " AND status = ?"
        parameters.append(status)

    query += " ORDER BY position, rowid"

    rows = db.execute(query, parameters)

    return [_decode_operation(row) for row in rows]


def update_operation(db, task_id, operation_id, **changes):
    """更新科研操作信息，返回是否找到并更新了对应操作。"""
    if not changes:
        return False

    fields = {
        "tool_id": "tool_id = :tool_id",
        "position": "position = :position",
        "parameters": "parameters = :parameters",
        "status": "status = :status",
        "started_at": "started_at = :started_at",
        "completed_at": "completed_at = :completed_at",
        "error": "error = :error",
    }

    if "parameters" in changes:
        changes["parameters"] = encode_json(changes["parameters"])

    assignments = ", ".join(fields[name] for name in changes)

    cursor = db.execute(
        f"""
        UPDATE operations
        SET {assignments}
        WHERE task_id = :task_id AND id = :operation_id
        """,
        {
            "task_id": task_id,
            "operation_id": operation_id,
            **changes,
        },
    )

    return cursor.rowcount > 0


def remove_operation(db, task_id, operation_id):
    """删除科研操作记录。"""
    row = db.execute(
        """
        DELETE FROM operations
        WHERE task_id = ? AND id = ?
        RETURNING *
        """,
        (task_id, operation_id),
    ).fetchone()

    return _decode_operation(row)