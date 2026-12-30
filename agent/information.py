"""LLM、补参界面和执行回复共用的科研信息。"""

import os

from llm.selection import fields
from runtime.inputs import input_ids, is_reference, make_input_resolver
from science.formats.properties import FIELD_GROUPS, describe, result_value
from science.visualization import figure_preview
from storage.conversations import conversation_dir
from storage.database import connect
from storage.objects import load_objects, update_object


# 只控制模型正文。完整科研对象仍以原 UUID 提供给工具和 Web。
def oversized(obj, directory):
    if obj.get("path") and obj.get("format") in ("json", "txt", "csv", "tsv", "parquet"):
        size = (directory / obj["path"]).stat().st_size
        if size > 256 * 1024:
            return {"size_bytes": size, "preview_omitted": "请用科研工具按需提取、筛选或汇总完整对象"}


class PreviewError(dict):
    """详细提示用于当前查阅，历史诊断只取异常类型和系统错误。"""

    def __init__(self, error):
        self.code = type(error).__name__
        if isinstance(error, OSError) and error.errno:
            super().__init__(preview_unavailable=self.code, errno=error.errno, reason=os.strerror(error.errno))
        else:
            super().__init__(preview_unavailable=str(error) or self.code)


def inspect_objects(data_root, conversation, objects, ids, loaded, *, content=False):
    """只检查本次需要的对象。磁盘读取完成后，再一次性提交新增属性。"""
    cid = conversation["id"]
    directory = conversation_dir(data_root, conversation)
    ids = list(dict.fromkeys(ids))
    missing = [
        key for key in ids
        if key not in objects or (
            objects[key]["path"] is None and "content" not in objects[key]
            and (content or objects[key]["properties"].keys().isdisjoint(FIELD_GROUPS))
        )
    ]
    if missing:
        with connect(data_root) as db:
            objects.update(load_objects(db, cid, missing))

    # 成员对象引用整张 obs/var 表时，可从父对象的字段清单取得列名。
    tables = {}
    for key in ids:
        obj = objects[key]
        source = obj.get("content")
        if (is_reference(source) and source.get("field") in ("obs", "var")
                and source.get("key") is None and "columns" not in obj["properties"]):
            tables[key] = source

    parents = {source["ref"] for source in tables.values()}
    if parents - objects.keys():
        with connect(data_root) as db:
            objects.update(load_objects(db, cid, list(parents - objects.keys())))

    additions = {}
    values = {}
    extra = {
        source["ref"] for source in tables.values()
        if source["ref"] in objects and source["field"] not in objects[source["ref"]]["properties"]
    } - set(ids)
    for key in [*ids, *extra]:
        obj = objects[key]
        if is_reference(obj.get("content")):
            # 成员引用是定位信息，不能把 ref、field、key 当成科研属性。
            continue
        requested = content and key not in extra
        try:
            if requested and (note := oversized(obj, directory)):
                values[key] = note
                continue
            if requested and obj["type"] == "figure" and obj["path"]:
                values[key] = figure_preview(obj, directory / obj["path"], loaded)
                continue
            props, value = describe(obj, directory, loaded, content=requested)
        except Exception as error:
            # 仅降级查阅，真正执行时仍由原生读取器报告错误。
            values[key] = PreviewError(error)
            continue
        if props:
            additions[key] = props
        if value is not None:
            values[key] = value

    for key, source in tables.items():
        parent = source["ref"]
        props = objects.get(parent, {}).get("properties", {}) | additions.get(parent, {})
        if source["field"] in props:
            additions[key] = {"columns": props[source["field"]]}

    if additions:
        with connect(data_root) as db:
            for key, props in additions.items():
                objects[key] = update_object(db, cid, key, properties=props)
    return values


def table_contents(data_root, conversation, context, ids, *, budget=None):
    """随执行结果附送时只给预算内的完整表。大文件保留引用供工具处理。"""
    directory = conversation_dir(data_root, conversation)
    objects = context["objects"]
    resolve = make_input_resolver(
        data_root, directory, objects, context["resources"], context["loaded"], {}, whole=set(),
    )
    values = {}
    for key in dict.fromkeys(ids):
        if budget == 0:
            break
        obj = objects[key]
        try:
            if budget is None and (note := oversized(obj, directory)):
                values[key] = note
                continue
            if obj["type"] in ("table", "vector", "Index") or obj["format"] == "parquet":
                value = result_value(resolve(key))
                if budget is not None:
                    size = len(value["preview_csv"])
                    if size > budget:
                        continue
                    budget -= size
                values[key] = value
            elif obj["format"] == "csv" and obj["path"]:
                # 上传文件及工具直接写出的 CSV 不带内部类型信息，按原文查阅。
                values[key] = {"preview_csv": (directory / obj["path"]).read_text(encoding="utf-8-sig")}
        except Exception as error:
            if budget is None:
                values[key] = PreviewError(error)
    return values


def messages_for(context, task_ids):
    ids = {mid for tid in task_ids for mid in context["tasks"][tid]["messages"]}
    return [msg for msg in context["messages"] if msg["id"] in ids]


def operation_info(op, tools):
    return {
        "tool": tools[op["tool_id"]]["name"],
        **op.get("execution", {}),
        **fields(op, "id", "purpose", "parameters", "save", "save_inputs", "outputs", "status", "error", "result"),
    }


def object_info(obj, values):
    result = fields(obj, "id", "name", "type", "format", "task_id", "properties")
    result["properties"] = {k: v for k, v in obj["properties"].items() if k != "csv_schema"}
    key = obj["id"]
    if key in values:
        if isinstance(values[key], tuple) and obj["type"] == "figure":
            result["preview"] = "attached"
        else:
            result["content"] = values[key]
    elif is_reference(obj.get("content")):
        result["content"] = obj["content"]
    return result


def build_information(context, selected, values, task_id, outputs):
    tools = context["tools"]
    # 只给输入概览和已请求的详情。已登记的成果只在 outputs 中出现一次。
    refs = {
        ref for tid in selected["tasks"] for op in context["plans"].get(tid, [])
        for ref in input_ids(op["parameters"])
    }
    inputs = refs & context["objects"].keys()
    resources = refs & context["resources"].keys()
    output_ids = {obj["id"] for obj in outputs}
    return {
        "tools": [
            fields(tools[key], "name", "summary", "parameters", "outputs")
            for key in sorted(selected["tools"])
        ],
        "objects": [
            object_info(context["objects"][key], values)
            for key in sorted((selected["objects"] | inputs) - output_ids)
        ],
        "outputs": [object_info(context["objects"][obj["id"]], values) for obj in outputs],
        "resources": [
            fields(context["resources"][key], "id", "type", "format",
                   "summary", "properties", "source")
            for key in sorted(selected["resources"] | resources)
        ],
        "tasks": [
            {
                **fields(context["tasks"][key], "id", "status", "summary", "result_title", "messages"),
                "operations": [operation_info(op, tools) for op in context["plans"][key]],
            }
            for key in sorted(selected["tasks"])
        ],
        "messages": messages_for(context, selected["tasks"]),
        "current_task_id": task_id,
    }
