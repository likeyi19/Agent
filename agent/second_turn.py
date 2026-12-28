"""补充所选信息，取得答复或维护当前任务的完整待执行计划。"""

from llm.planning import parameter_values, plan
from llm.selection import Details, overview
from runtime.inputs import input_ids
from storage.catalog import load_resources, load_tools
from storage.database import connect, encode_json
from storage.operations import (
    create_operation, list_operations, remove_operation, update_operation,
)

from .interaction import ask_parameters, missing_parameters, reply, run_batch
from .information import build_information, inspect_objects


def prepare_information(data_root, conversation, context, selected, selection, task_id):
    """详情覆盖原概览，selected 只记录已经展示的 ID。"""
    tool_ids = context["tool_ids"]
    unavailable = [name for name in selection.tools if name not in tool_ids]
    requested = {
        "tools": {tool_ids[name] for name in selection.tools if name in tool_ids},
        "resources": set(selection.resources),
        "objects": set(selection.objects),
        "tasks": set(selection.tasks),
    }
    if task_id is not None and task_id not in selected["tasks"]:
        requested["tasks"].add(task_id)

    plans = context["plans"]
    with connect(data_root) as db:
        for key in requested["tasks"] - plans.keys():
            task = context["tasks"][key]
            plans[key] = list_operations(db, key) if task["operations"] else []

        if task_id in requested["tasks"]:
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

        to_load = [i for i in requested["tools"] if "parameters" not in context["tools"][i]]
        context["tools"].update(load_tools(db, to_load))
        context["resources"].update(load_resources(db, list(requested["resources"])))

    values = inspect_objects(
        data_root, conversation, context["objects"], requested["objects"],
        context["loaded"], content=True,
    )
    for kind, ids in requested.items():
        selected[kind].update(ids)
    return values, any(requested.values()), unavailable


def save_operations(db, task_id, planned, context):
    """保留历史操作，只对本次计划中的待执行部分增删改。"""
    old = context["plans"][task_id]
    pending = {op["id"]: op for op in old if op["status"] == "pending"}
    start = 1 + max((op["position"] for op in old if op["status"] != "pending"), default=-1)
    available = context["objects"].keys() | context["resources"].keys()
    operations, ids = [], {}

    for index, item in enumerate(planned, 1):
        tool_id = context["tool_ids"][item.tool]
        op = pending.pop(item.id) if item.id is not None else None
        if item.parameters is None:
            if op is None or op["tool_id"] != tool_id:
                raise ValueError("新增或更换工具时需要提供参数列表")
            params = op["parameters"]
        else:
            params = parameter_values(
                item.parameters, ids, context["tools"][tool_id]["parameters"], context["objects"],
            )

        for ref in input_ids(params):
            if ref not in available:
                raise ValueError(f"输入不存在或引用了尚未执行的操作：{ref}")

        position = start + index - 1
        if op is None:
            op = create_operation(db, task_id, tool_id, params, position)
        else:
            changes = {}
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
                op.update(changes)

        available.add(op["id"])
        ids[index] = op["id"]
        operations.append(op)

    for key in pending:
        remove_operation(db, task_id, key)
    context["plans"][task_id] = [op for op in old if op["status"] != "pending"] + operations
    return operations


def second_turn(client, model, data_root, conversation, task_id, context, *,
                decision=None, operations=None):
    """同一循环处理查询、规划、执行和答复。结构化补参从执行处进入。"""
    task = context["tasks"].get(task_id)
    selected = {key: set() for key in ("tools", "resources", "objects", "tasks")}
    values = {}
    outputs = [
        obj for obj in context["objects"].values()
        if task and obj["task_id"] == task_id
    ]
    if operations is not None:
        selected["tasks"].add(task_id)
        selected["tools"].update(op["tool_id"] for op in operations)

    executed = set()
    ran = False
    selection = decision
    overview_requested = False
    while True:
        if operations is not None:
            missing = missing_parameters(operations, context["tools"])
            if missing:
                return ask_parameters(data_root, conversation, task, operations, missing,
                                      context["objects"], context["loaded"])
            outputs.extend(run_batch(data_root, conversation, task, operations, context, values))
            # 用过的工具已有执行记录，后续仅保留尚未使用的定义。
            selected["tools"].difference_update(op["tool_id"] for op in operations)
            operations = None
            ran = True
            overview_requested = False

        show_overview = False
        unavailable = []
        if selection is not None:
            extra, changed, unavailable = prepare_information(
                data_root, conversation, context, selected, selection, task_id,
            )
            values.update(extra)
            show_overview = not changed and (selection is not decision or bool(unavailable))
            selection = None

        info = build_information(context, selected, values, task_id, outputs)
        if unavailable:
            info["unavailable_tools"] = unavailable
        if show_overview:
            if overview_requested:
                with connect(data_root) as db:
                    return reply(db, conversation["id"], task,
                                 "没有可补充的新信息，已暂停处理。", outputs=outputs)
            info["overview"] = overview(context, exclude=selected)
        overview_requested = show_overview

        try:
            result = plan(client, model, info)
            if ran and task["status"] == "failed" and result.message is None:
                raise ValueError("失败后应说明执行结果")
        except Exception as error:
            if not ran:
                raise
            text = "已保存本次执行结果，未能确认整个任务是否完成。"
            if task["status"] == "failed":
                failed = next(op for op in context["plans"][task_id] if op["status"] == "failed")
                name = context["tools"][failed["tool_id"]]["name"]
                text = f"{name} 执行失败，已停止后续操作。"
                if outputs:
                    text += "已保存的成果见附件。"
            with connect(data_root) as db:
                response = reply(db, conversation["id"], task, text, outputs=outputs)
            return {**response, "summary_error": type(error).__name__}

        if result.more is not None:
            selection = result.more
            continue
        # 执行前先拿齐工具定义，清单外的工具也沿用 more 的反馈和暂停逻辑。
        missing_tools = [op.tool for op in result.operations
                         if context["tool_ids"].get(op.tool) not in selected["tools"]]
        if missing_tools:
            selection = Details(tools=missing_tools, objects=[], resources=[], tasks=[])
            continue
        with connect(data_root) as db:
            if result.message is not None:
                return reply(db, conversation["id"], task, result.message,
                             complete=result.task_complete, summary=result.task_summary, outputs=outputs,
                             downloads=result.downloads, display=result.display)
            if not task or task["status"] != "pending":
                raise ValueError("科研操作需要待执行任务，重跑请先复制原任务")
            signature = tuple(op.model_dump_json(exclude={"id"}) for op in result.operations)
            if signature in executed:
                return reply(db, conversation["id"], task,
                             "下一步与本次已执行的计划重复，已暂停并保留现有结果。", outputs=outputs)
            operations = save_operations(db, task_id, result.operations, context)
            executed.add(signature)
