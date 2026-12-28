"""登记用户消息、选择信息、创建或继续科研任务。"""

from llm.selection import fields, select
from runtime.inputs import input_ids, map_references
from runtime.output import planned_parameters
from storage.catalog import list_resources, list_tools, load_tools
from storage.conversations import append_message
from storage.database import connect
from storage.objects import list_objects
from storage.operations import create_operation, list_operations
from storage.overview import read_history
from storage.tasks import add_task_messages, create_task, update_task

from .interaction import reply


def copy_operations(db, source_id, task_id, context):
    """按原有顺序复制操作；只替换操作引用，保留对象和资源 UUID。"""
    source = list_operations(db, source_id)
    tools = load_tools(db, list({op["tool_id"] for op in source}))
    context["tools"].update(tools)
    context["plans"][source_id] = source
    replacements = {}
    copied = []

    def remap(ref):
        return {**ref, "ref": replacements.get(ref["ref"], ref["ref"])}

    for old in source:
        # 跨批次的输入是上次运行的成果。等本次产生新成果后再规划后续步骤。
        if any(context["objects"].get(ref, {}).get("task_id") == source_id
               for ref in input_ids(old["parameters"])):
            break
        tool = tools[old["tool_id"]]
        parameters = map_references(old["parameters"], remap)
        op = create_operation(
            db, task_id, old["tool_id"],
            planned_parameters(tool, parameters), position=len(copied),
        )
        replacements[old["id"]] = op["id"]
        copied.append(op)

    context["plans"][task_id] = copied
    return [[tools[op["tool_id"]]["name"], op["status"]] for op in copied]


def read_context(db, conversation_id):
    tasks, messages = read_history(db, conversation_id)
    tools = sorted(list_tools(db), key=lambda tool: tool["name"])
    resources = sorted(list_resources(db), key=lambda resource: resource["id"])
    objects = list_objects(db, conversation_id)
    return {
        "tools": {tool["id"]: tool for tool in tools},
        "tool_ids": {tool["name"]: tool["id"] for tool in tools},
        "resources": {r["id"]: r for r in resources},
        "objects": {obj["id"]: obj for obj in objects},
        "tasks": tasks,
        "plans": {},
        "messages": messages,
        "loaded": {},
    }


def first_turn(client, model, data_root, conversation_id, content, attachments=None):
    """第一轮只决定消息归属和要查阅的信息。"""
    with connect(data_root) as db:
        context = read_context(db, conversation_id)
        current = append_message(db, conversation_id, "user", content, attachments)
    context["current"] = fields(current, "id", "role", "content", "attachments")
    tasks = context["tasks"]
    decision = select(client, model, context)
    task = tasks[decision.task_id] if decision.task_id is not None else None
    message_ids = []

    with connect(data_root) as db:
        if decision.new_task:
            source = task
            task = create_task(db, conversation_id, summary=decision.task_summary or content)
            task.update(messages=[], operations=[])
            if source is not None:
                if source["status"] == "running":
                    raise ValueError("原任务正在执行")
                task["operations"] = copy_operations(db, source["id"], task["id"], context)
                if len(task["operations"]) < len(source["operations"]):
                    decision.tasks.append(source["id"])
                    decision.tools.extend(name for name, _ in source["operations"])
                # 复用原需求的消息关联，不复制正文、结果或历史回复。
                related = set(source["messages"])
                message_ids.extend(
                    m["id"] for m in context["messages"] if m["id"] in related and m["role"] == "user"
                )
            tasks[task["id"]] = task
            decision.task_id = task["id"]
        elif task and decision.task_summary and decision.task_summary != task["summary"]:
            task["summary"] = decision.task_summary
            update_task(db, conversation_id, task["id"], summary=task["summary"])

        message_ids.append(current["id"])
        if task is not None:
            add_task_messages(db, task, message_ids)
            task["messages"].extend(message_ids)
        if decision.message is not None:
            context["reply"] = reply(db, conversation_id, task, decision.message,
                                     complete=decision.task_complete)

    return decision, context
