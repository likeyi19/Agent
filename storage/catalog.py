"""全局科学工具和科学资源清单管理。"""

from .database import decode_json, encode_json, new_id


def list_tools(db):
    """获取全部科学工具的概览。"""
    rows = db.execute(
        "SELECT id, name, summary FROM tools WHERE name != 'web.native.call'"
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
    ids = (ids,) if isinstance(ids, str) else tuple(ids)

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


def load_tools(db, tool_ids, *, expand=True):
    """加载指定科学工具的完整定义。"""
    records = _load_records(db, "tools", tool_ids, ("parameters", "outputs"))
    if expand:
        from catalog import tools as index
        from runtime.functions import describe_function
        for key, record in records.items():
            if not record["summary"] or index().get(record["name"], {}).get("id") == key:
                records[key] = describe_function(record)
    return records


def resolve_tools(db, context, names):
    """查阅只解析定义。未登记的函数先按全名暂存于本次请求。"""
    from runtime.functions import describe_function, discoverable
    tools, ids = context["tools"], context["tool_ids"]
    keys, unavailable = [], []
    for name in dict.fromkeys(names):
        if name in ids:
            key = ids[name]
            if "parameters" not in tools[key]:
                keys.append(key)
        elif name not in tools:
            if discoverable(name):
                tools[name] = describe_function(dict(name=name, parameters={}, outputs={}))
            else:
                unavailable.append(name)
    tools.update(load_tools(db, keys))
    return unavailable


def ensure_tool(db, name, *, summary="", parameters=None):
    """与首次引用它的操作同事务登记，复用已存在的 UUID。"""
    db.execute("""INSERT INTO tools(id,name,summary,parameters) VALUES (?,?,?,?)
                  ON CONFLICT(name) DO NOTHING""",
               (new_id(), name, summary, encode_json(parameters or {})))
    return db.execute("SELECT id FROM tools WHERE name=?", (name,)).fetchone()[0]


def load_resources(db, resource_ids):
    """加载指定科学资源的完整信息。"""
    return _load_records(
        db, "resources", resource_ids, ("source", "properties")
    )


def insert_tools(db, tools, *, update=False):
    """默认只新增。显式部署时按 UUID 更新定义，保留历史操作的引用。"""
    sql = """
        INSERT INTO tools (
            id, name, summary, parameters, outputs
        ) VALUES (?, ?, ?, ?, ?)
    """
    if update:
        sql += """
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name, summary=excluded.summary,
                parameters=excluded.parameters, outputs=excluded.outputs
            WHERE (name, summary, parameters, outputs) IS NOT
                  (excluded.name, excluded.summary, excluded.parameters, excluded.outputs)
        """
    db.executemany(
        sql,
        (
            (
                tool["id"],
                tool["name"],
                tool.get("summary", ""),
                encode_json(tool.get("parameters", {})),
                encode_json(tool.get("outputs", {"return": {}})),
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
