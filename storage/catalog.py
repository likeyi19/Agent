"""全局科学工具和科学资源清单管理。"""

from .database import decode_json, encode_json


def list_tools(db):
    """获取全部科学工具的概览。"""
    rows = db.execute(
        "SELECT id, name, summary FROM tools"
    )

    return [dict(row) for row in rows]


def list_resources(db):
    """获取全部科学资源的概览。"""
    rows = db.execute(
        "SELECT id, type, format, summary FROM resources"
    )

    return [dict(row) for row in rows]


def _load_records(db, table, ids, json_fields):
    """按 ID 加载清单记录并解析 JSON 字段。"""
    if isinstance(ids, str):
        ids = [ids]

    if not ids:
        return {}

    placeholders = ", ".join("?" for _ in ids)

    rows = db.execute(
        f"SELECT * FROM {table} WHERE id IN ({placeholders})",
        ids,
    )

    records = {}

    for row in rows:
        record = dict(row)

        for field in json_fields:
            record[field] = decode_json(record[field])

        records[record["id"]] = record

    return records


def load_tools(db, tool_ids):
    """加载指定科学工具的完整定义。"""
    return _load_records(
        db, "tools", tool_ids, ("parameters", "outputs")
    )


def load_resources(db, resource_ids):
    """加载指定科学资源的完整信息。"""
    return _load_records(
        db, "resources", resource_ids, ("source", "properties")
    )


def insert_tools(db, tools):
    """批量登记科学工具。"""
    db.executemany(
        """
        INSERT INTO tools (
            id, name, summary, parameters, outputs
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            (
                tool["id"],
                tool["name"],
                tool["summary"],
                encode_json(tool["parameters"]),
                encode_json(tool["outputs"]),
            )
            for tool in tools
        ),
    )


def insert_resources(db, resources):
    """批量登记科学资源。"""
    db.executemany(
        """
        INSERT INTO resources (
            id, type, format, summary, source,
            object_id, properties, path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            (
                resource["id"],
                resource["type"],
                resource["format"],
                resource["summary"],
                encode_json(resource["source"]),
                resource.get("object_id"),
                encode_json(resource["properties"]),
                resource["path"],
            )
            for resource in resources
        ),
    )