"""登记用户消息、选择信息、创建或继续科研任务。"""

from catalog import tools as tool_index
from runtime.inputs import input_ids, map_references
from runtime.output import planned_parameters
from storage.catalog import list_resources, list_tools, load_tools
from storage.database import connect
from storage.objects import list_objects
from storage.operations import create_operation, list_operations
from storage.overview import read_history
from storage.tasks import continuations, add_task_messages, create_task, update_task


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
            planned_parameters(tool, parameters, old.get("outputs", ())), position=len(copied), save=old["save"],
            purpose=old.get("purpose"), save_inputs=old.get("save_inputs"), outputs=old.get("outputs"),
        )
        replacements[old["id"]] = op["id"]
        copied.append(op)

    context["plans"][task_id] = copied
    return [[tools[op["tool_id"]]["name"], op["status"]] for op in copied]


def read_context(db, conversation_id, current_id=None):
    tasks, messages = read_history(db, conversation_id, current_id)
    tools = list_tools(db)
    index = tool_index()
    # 历史操作保留全部工具身份。概览只取固定入口，运行时可用名称由 available_names 补充。
    fixed = [t for t in tools if index.get(t["name"], {}).get("id") == t["id"]]
    resources = sorted(list_resources(db), key=lambda resource: resource["id"])
    objects = list_objects(db, conversation_id)
    return {
        "tool_overview": sorted(fixed, key=lambda tool: tool["name"]),
        "tools": {tool["id"]: tool for tool in tools},
        "tool_ids": {tool["name"]: tool["id"] for tool in tools},
        "resources": {r["id"]: r for r in resources},
        # 文件集合在附加时已展开成有序成员，集合本身不作为科研输入。
        "objects": {obj["id"]: obj for obj in objects if obj["type"] != "collection"},
        "tasks": tasks,
        "parents": continuations(db, conversation_id),
        "plans": {},
        "messages": messages,
        "loaded": {},
    }


def bind_task(data_root, conversation_id, context, decision):
    """用户消息的第一次有效决策确定任务归属，后续工具调用不重复创建任务。"""
    tasks, current = context["tasks"], context["current"]
    content = current["content"]
    if not decision.action:
        raise ValueError("缺少任务归属")
    task = tasks[decision.task_id] if decision.task_id is not None else None
    language = decision.reply_language or (task and task["reply_language"])
    if decision.action in ("ask", "present"):
        context["current"]["query"] = decision.action
    message_ids = []

    with connect(data_root) as db:
        if decision.action == "new":
            source = task
            task = create_task(db, conversation_id, summary=decision.task_summary or content,
                               reply_language=language)
            task.update(messages=[], operations=[])
            if source is not None:
                if source["status"] == "running":
                    raise ValueError("原任务正在执行")
                task["operations"] = copy_operations(db, source["id"], task["id"], context)
                if decision.more and len(task["operations"]) < len(source["operations"]):
                    decision.more.tasks.append(source["id"])
                    decision.more.tools.extend(name for name, _ in source["operations"])
                # 复用原需求的消息关联，不复制正文、结果或历史回复。
                related = set(source["messages"])
                message_ids.extend(
                    m["id"] for m in context["messages"] if m["id"] in related and m["role"] == "user"
                )
            tasks[task["id"]] = task
            decision.task_id = task["id"]
        elif decision.action == "continue":
            if (not task or task["status"] not in ("pending", "failed", "canceled")
                    or task["id"] in context["parents"].values()):
                raise ValueError("请选择尚未完成的最新任务")
            summary = decision.task_summary or task["summary"]
            if task["status"] != "pending":
                source_id = task["id"]
                task = create_task(db, conversation_id, summary=summary, reply_language=language)
                task.update(messages=[], operations=[])
                tasks[task["id"]] = task
                context["parents"][task["id"]] = source_id
                decision.task_id = task["id"]
            if summary != task["summary"] or language != task["reply_language"]:
                task.update(summary=summary, reply_language=language)
                update_task(db, conversation_id, task["id"], summary=summary, reply_language=language)

        message_ids.append(current["id"])
        # 查阅期间不把原任务标记为当前作业，取消提问不应取消待补参任务。
        if task is not None and "query" not in context["current"]:
            add_task_messages(db, task, message_ids)
            task["messages"].extend(message_ids)
        if task:
            from storage.conversations import update_request
            changes = {}
            if decision.action == "continue":
                changes = dict(resume_from=context["parents"].get(task["id"], task["id"]), followup=True)
                if not context.get("web"):
                    db.execute("UPDATE messages SET request='{}' WHERE id=?", (current["id"],))
                    changes["state"] = "running"
            update_request(db, conversation_id, current["id"], target=task["id"],
                           query=current.get("query"), **changes)
    return task, language
