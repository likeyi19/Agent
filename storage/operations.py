"""科研操作管理。"""

from .database import decode_json, encode_json, new_id


def _decode_operation(row):
    """解析科研操作记录。"""
    if row is None:
        return None

    operation = dict(row)
    operation["save"] = bool(operation["save"])
    operation["parameters"] = decode_json(operation["parameters"])

    for key in ("save_inputs", "outputs", "execution"):
        if operation.get(key) is None:
            operation.pop(key, None)
        else:
            operation[key] = decode_json(operation[key])
    return operation


def create_operation(db, task_id, tool_id, parameters=None, position=None, *,
                     save=True, save_inputs=None, outputs=None, purpose=None):
    """创建科研操作，未指定位置时追加到任务末尾。"""
    row = db.execute(
        """
        INSERT INTO operations (
            id, task_id, tool_id, position, parameters, save, save_inputs, outputs, purpose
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
            :parameters, :save, :save_inputs, :outputs, :purpose
        )
        RETURNING *
        """,
        {
            "id": new_id(),
            "task_id": task_id,
            "tool_id": tool_id,
            "position": position,
            "save": save,
            "purpose": purpose,
            "save_inputs": encode_json(save_inputs) if save_inputs is not None else None,
            "outputs": encode_json(outputs) if outputs is not None else None,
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
        "save": "save = :save",
        "purpose": "purpose = :purpose",
        "save_inputs": "save_inputs = :save_inputs",
        "outputs": "outputs = :outputs",
        "parameters": "parameters = :parameters",
        "status": "status = :status",
        "execution": "execution = :execution",
        "started_at": "started_at = :started_at",
        "completed_at": "completed_at = :completed_at",
        "error": "error = :error",
    }

    for name in ("parameters", "save_inputs", "outputs", "execution"):
        if name in changes and changes[name] is not None:
            changes[name] = encode_json(changes[name])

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