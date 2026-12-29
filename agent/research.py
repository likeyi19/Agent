"""补充所选信息，取得答复或维护当前任务的完整待执行计划。"""

from llm.planning import parameter_values
from llm.selection import Details, initial_information
from llm.session import Session
from .context import bind_task
from runtime.inputs import input_ids
from storage.catalog import ensure_tool, load_resources, resolve_tools
from storage.database import connect, encode_json
from storage.operations import (
    create_operation, list_operations, remove_operation, update_operation,
)

from .interaction import ask_parameters, missing_parameters, reply, run_batch
from .information import build_information, inspect_objects, table_contents, operation_info, object_info
from .notices import notice


def prepare_information(data_root, conversation, context, selected, selection, task_id):
    """已取过的工具详情直接从本轮上下文中获取。"""
    tool_ids = context["tool_ids"]
    tables = set(selection.tables or ()) - selected["tables"]
    requested = {
        "tools": set(),
        "resources": set(selection.resources),
        "objects": set(selection.objects) | tables,
        "tasks": set(selection.tasks),
    }
    if task_id is not None and task_id not in selected["tasks"]:
        requested["tasks"].add(task_id)

    plans = context["plans"]
    with connect(data_root) as db:
        for key in requested["tasks"] - plans.keys():
            task = context["tasks"][key]
            plans[key] = list_operations(db, key) if task["operations"] else []

        if task_id in requested["tasks"] and "query" not in context["current"]:
            for op in plans[task_id]:
                if op["status"] != "pending":
                    continue
                requested["tools"].add(op["tool_id"])
                for ref in input_ids(op["parameters"]):
                    if ref in context["resources"]:
                        requested["resources"].add(ref)

        for kind, ids in requested.items():
            ids.difference_update(selected[kind])
            unknown = ids - context[kind].keys()
            if unknown:
                raise LookupError(f"当前清单中没有对应记录：{unknown}")

        context["resources"].update(load_resources(db, requested["resources"]))
        names = selection.tools + [context["tools"][key]["name"] for key in requested["tools"]]
        unavailable = resolve_tools(db, context, names)
        requested["tools"].update(tool_ids.get(n, n) for n in names if n not in unavailable)
        requested["tools"].difference_update(selected["tools"])

    values = inspect_objects(
        data_root, conversation, context["objects"], requested["objects"],
        context["loaded"], content=True,
    )
    for kind, ids in requested.items():
        selected[kind].update(ids)
    if tables:
        requested["objects"].update(tables)
        values.update(table_contents(data_root, conversation, context, tables))
        selected["tables"].update(tables)
    return values, requested, unavailable


def save_operations(db, task_id, planned, context):
    """保留历史操作，只对本次计划中的待执行部分增删改。"""
    old = context["plans"][task_id]
    pending = {op["id"]: op for op in old if op["status"] == "pending"}
    start = 1 + max((op["position"] for op in old if op["status"] != "pending"), default=-1)
    available = context["objects"].keys() | context["resources"].keys()
    operations, ids = [], {}
    known = context["tool_ids"]
    added = {name: ensure_tool(db, name) for name in {p.tool for p in planned} - known.keys()}

    for index, item in enumerate(planned, 1):
        tool_id = known.get(item.tool) or added[item.tool]
        tool = context["tools"][known.get(item.tool, item.tool)]
        op = pending.pop(item.id) if item.id is not None else None
        if item.parameters is None:
            if op is None or op["tool_id"] != tool_id:
                raise ValueError("新增或更换工具时需要提供参数列表")
            params = op["parameters"]
        else:
            params = parameter_values(
                item.parameters, ids, tool["parameters"], context["objects"],
            )

        for ref in input_ids(params):
            if ref not in available:
                raise ValueError(f"输入不存在或引用了尚未执行的操作：{ref}")

        options = {}
        for key in ("save_inputs", "outputs"):
            value = getattr(item, key)
            if value is not None:
                options[key] = [v.model_dump() for v in value] if key == "outputs" else value
            elif op and op["tool_id"] != tool_id:
                options[key] = None
        effective = (op or {}) | options
        for key in effective.get("save_inputs") or ():
            if key not in params or not list(input_ids(params[key])):
                raise ValueError(f"save_inputs 需要输入引用：{key}")
        for output in effective.get("outputs") or ():
            key = output["parameter"]
            if key not in params or not isinstance(params[key], (str, list)) or not params[key]:
                raise ValueError(f"输出参数 {key} 需要文件名或目录名")
        position = start + index - 1
        if op is None:
            op = create_operation(db, task_id, tool_id, params, position, save=item.save is not False, **options)
        else:
            changes = {k:v for k,v in options.items() if op.get(k) != v}
            if item.save is not None and item.save != op["save"]:
                changes["save"] = item.save
            if op["position"] != position:
                changes["position"] = position
            if op["tool_id"] != tool_id:
                changes["tool_id"] = tool_id
            # parameters=null 保留原参数；显式 0、false 和 null 必须区分。
            if params is not op["parameters"] and encode_json(params) != encode_json(op["parameters"]):
                changes["parameters"] = params
            if changes:
                if not update_operation(db, task_id, op["id"], **changes):
                    raise LookupError(op["id"])
                op = op | changes
                for key in options:
                    if options[key] is None:
                        op.pop(key, None)

        available.add(op["id"])
        ids[index] = op["id"]
        operations.append(op)

    for key in pending:
        remove_operation(db, task_id, key)
    for name, key in added.items():
        context["tools"][key] = context["tools"].pop(name) | {"id": key}
    known.update(added)
    context["plans"][task_id] = [op for op in old if op["status"] != "pending"] + operations
    return operations


def research(client, model, root, conversation, context, task_id=None, operations=None):
    """每个请求只保留一段模型上下文。补参从执行处进入，指定任务从只读记录进入。"""
    cid = conversation["id"]
    current = context["current"]
    task = context["tasks"].get(task_id)
    bound = task is not None
    language = task.get("reply_language") if task else None
    catalog, initial = initial_information(context)
    session = Session(client, model, catalog)
    selected = {kind: set() for kind in ("tools", "resources", "objects", "tasks", "tables")}
    sent_messages = {m["id"] for m in initial["messages"]}
    outputs = [obj for obj in context["objects"].values() if task and obj["task_id"] == task_id]
    last_request = last_batch = None
    ran = False
    info, images = {}, {}

    def finish(text, decision=None):
        with connect(root) as db:
            return reply(db, cid, task, text, current=current, outputs=outputs,
                         complete=decision.task_complete if decision else False,
                         summary=decision.task_summary if decision else None,
                         downloads=decision.downloads if decision else (),
                         display=decision.display if decision else ())

    def inspect(selection):
        values, delta, unavailable = prepare_information(
            root, conversation, context, selected, selection, task_id)
        relevant = [o for o in outputs if o["id"] in delta["objects"] or task_id in delta["tasks"]]
        data = build_information(context, delta, values, task_id, relevant)
        data["messages"] = [m for m in data["messages"] if m["id"] not in sent_messages]
        sent_messages.update(m["id"] for m in data["messages"])
        if unavailable:
            data["unavailable_tools"] = unavailable
        return data, {k:v for k,v in values.items() if isinstance(v, tuple)}

    if current.get("query"):
        data, images = inspect(Details(tools=[], objects=[], resources=[], tasks=[task_id]))
        initial["target"] = data
    if operations is not None:
        initial["task"] = task["summary"]
    while True:
        if operations is not None:
            missing = missing_parameters(operations, context["tools"])
            if missing:
                return ask_parameters(root, conversation, task, operations, missing,
                                      context["objects"], context["loaded"])
            values = {}
            fresh = run_batch(root, conversation, task, operations, context, values)
            selected["tables"].update(k for k, v in values.items()
                                      if isinstance(v, dict) and "preview_csv" in v)
            outputs.extend(fresh)
            info = {"status": task["status"],
                    "operations": [operation_info(o, context["tools"]) for o in operations],
                    "outputs": [object_info(o, values) for o in fresh]}
            ran = True
            operations = None

        if bound:
            info.update(current_task_id=task_id, reply_language=language, query=current.get("query"))
        try:
            decision = session.decide(initial | info if initial else info, images)
            initial, images = {}, {}
            if ran and task["status"] == "failed" and not decision.message:
                raise ValueError("执行失败后应说明已保留成果和未完成的任务")
        except Exception as error:
            if not ran:
                raise
            text = notice(language, "incomplete")
            if task["status"] == "failed":
                failed = next(o for o in context["plans"][task_id] if o["status"] == "failed")
                text = notice(language, "failed").format(tool=context["tools"][failed["tool_id"]]["name"])
            if outputs:
                text += " " + notice(language, "saved")
            return {**finish(text), "summary_error": type(error).__name__}

        if not bound:
            direct_new = decision.action == "new" and decision.task_id is None and decision.operations
            task, language = bind_task(root, cid, context, decision)
            task_id = task["id"] if task else None
            bound = True
            if direct_new:
                # 新任务的目标和操作已经在本次模型上下文中，无历史证据需要自动补发。
                selected["tasks"].add(task_id)
            outputs = [o for o in context["objects"].values() if task and o["task_id"] == task_id]
        if decision.message is not None:
            return finish(decision.message, decision)
        if decision.operations and current.get("query"):
            raise ValueError("查阅已有结果时不能执行科研操作")

        # 操作 ID 也属于修改内容。被拒绝的提交不能占用已执行批次的位置。
        request = decision.more or decision.operations
        if request == last_request or request == last_batch:
            return finish(notice(language, "no_more" if decision.more else "repeated"))
        last_request = request
        try:
            if decision.more:
                info, images = inspect(decision.more)
                continue
            if not task or task["status"] != "pending":
                raise ValueError("科研操作需要待执行任务，重跑请先复制原任务")
            with connect(root) as db:
                missing = resolve_tools(db, context, [op.tool for op in decision.operations])
                if missing:
                    info = {"unavailable_tools": missing}
                    continue
                if task_id not in context["plans"]:
                    context["plans"][task_id] = list_operations(db, task_id)
                operations = save_operations(db, task_id, decision.operations, context)
            last_batch = decision.operations
        except (ValueError, LookupError, ImportError, AttributeError) as error:
            # 仅纠正查阅或计划提交阶段的错误，不自动重试已开始的科研操作。
            info = {"error": str(error), "executed": False,
                    "available_outputs": [o["id"] for o in outputs]}
