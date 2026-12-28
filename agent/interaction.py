"""规划完成和用户直接补参共用同一条执行路径。"""

from llm.selection import fields
from runtime.execute import execute_task
from runtime.inputs import input_ids
from runtime.output import automatic_parameters
from science.formats.properties import FIELD_GROUPS, result_value
from storage.catalog import load_tools
from storage.conversations import append_message
from storage.database import connect, encode_json
from storage.operations import list_operations, update_operation
from storage.tasks import add_task_messages, update_task

from .information import inspect_objects


def reply(db, cid, task, text, *, complete=False, summary=None, outputs=(), downloads=(), display=()):
    """附件始终保留。只有需求已满足且没有待执行操作才结束任务。"""
    message = append_message(db, cid, "assistant", text, [o["id"] for o in outputs],
                             downloads=downloads, display=display)
    if task:
        add_task_messages(db, task, message["id"])
        finished = complete and task["status"] == "pending" and not any(
            status == "pending" for _, status in task["operations"]
        )
        if finished or (summary and summary != task["summary"]):
            update_task(db, cid, task["id"], "completed" if finished else None, summary=summary or None)
    result = {"task_id": task["id"] if task else None, "message": message}
    if outputs:
        result["outputs"] = outputs
    return result


def missing_parameters(operations, tools):
    """省略和显式传入 null、false、0 含义不同。"""
    missing = {}
    for op in operations:
        tool = tools[op["tool_id"]]
        params = op["parameters"]
        automatic = automatic_parameters(tool)
        requested = {k for k, v in params.items() if v == {"ask": True}}
        for name in requested:
            if name not in tool["parameters"] or name in automatic:
                raise ValueError(f"不可交给用户填写的参数：{name}")
        for name, definition in tool["parameters"].items():
            required = definition.get("required") and "default" not in definition
            if name not in requested and (name in params or name in automatic or not required):
                continue
            item = {
                "operation_id": op["id"], "tool": tool["name"],
                "name": name, "definition": definition,
            }
            if "choices" in definition:
                item["choices"] = definition["choices"]
            elif definition.get("type") == "boolean":
                item["choices"] = [True, False]
            missing[op["id"], name] = item
    return missing


def ask_parameters(data_root, conversation, task, operations, missing, objects, loaded):
    """固定选项直接返回，其他输入按来源展示字段，不猜测某个参数属于哪一列。"""
    need_fields = {op_id for (op_id, _), item in missing.items() if "choices" not in item}
    refs = {
        op["id"]: list(dict.fromkeys(r for r in input_ids(op["parameters"]) if r in objects))
        for op in operations if op["id"] in need_fields
    }
    ids = list(dict.fromkeys(key for group in refs.values() for key in group))
    inspect_objects(data_root, conversation, objects, ids, loaded)
    groups = {}
    for key in ids:
        obj = objects[key]
        options = fields(obj["properties"], *FIELD_GROUPS)
        groups[key] = {"name": obj["name"], "fields": {k: v for k, v in options.items() if v}}

    lines = []
    for (op_id, name), item in missing.items():
        if "choices" not in item:
            item["inputs"] = refs.get(op_id, [])
        desc = item["definition"].get("description", "")
        lines.append(f"- {item['tool']} · {name}  {desc}".rstrip())

    with connect(data_root) as db:
        result = reply(db, conversation["id"], task, "请补充以下参数：\n" + "\n".join(lines))
    return {**result, "missing": list(missing.values()), "inputs": groups}


def supply_parameters(db, context, task_id, answers):
    """只填本任务仍缺的参数。提交的选择也作为用户消息关联到任务。"""
    task = context["tasks"].get(task_id)
    if not task or task["status"] != "pending":
        raise ValueError("没有可补参的待执行任务")
    plan = list_operations(db, task_id)
    context["plans"][task_id] = plan
    operations = [op for op in plan if op["status"] == "pending"]
    by_id = {op["id"]: op for op in operations}
    tools = load_tools(db, list({op["tool_id"] for op in operations}))
    context["tools"].update(tools)
    missing = missing_parameters(operations, tools)
    lines = []
    for op_id, values in answers.items():
        for name, value in values.items():
            item = missing.get((op_id, name))
            if item is None:
                raise ValueError(f"当前没有要求补充 {name}")
            by_id[op_id]["parameters"][name] = value
            lines.append(f"{item['tool']} · {name} = {encode_json(value)}")
        if values:
            update_operation(db, task_id, op_id, parameters=by_id[op_id]["parameters"])
    if not lines:
        raise ValueError("需要提供具体参数")

    current = append_message(db, task["conversation_id"], "user", "\n".join(lines))
    add_task_messages(db, task, current["id"])
    task["messages"].append(current["id"])
    context["current"] = fields(current, "id", "role", "content", "attachments")
    return operations


def run_batch(data_root, conversation, task, operations, context, values):
    """只运行本批操作。后续按新成果 UUID 取值，原输入 UUID 仍指向原数据。"""
    outputs = execute_task(
        data_root, conversation, task["id"], operations, context["tools"],
        context["objects"], context["resources"], loaded={},
        preloaded=context["loaded"], finalize=False,
    )
    if any(op["status"] == "failed" for op in operations):
        task["status"] = "failed"
    plan = context["plans"][task["id"]]
    task["operations"] = [[context["tools"][op["tool_id"]]["name"], op["status"]] for op in plan]

    for obj in outputs:
        key = obj["id"]
        context["objects"][key] = obj
        value = result_value(context["loaded"].get(key))
        if value is not None:
            values[key] = value
    return outputs
