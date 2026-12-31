"""补充所选信息，取得答复或维护当前任务的完整待执行计划。"""

import json
import logging

from pydantic import ValidationError

from llm.planning import parameter_values
from llm.selection import Details, initial_information
from llm.session import DecisionError, Session, IncompleteResponse
from .context import bind_task
from runtime.inputs import input_ids, map_references
from storage.tasks import create_task, task_chain
from storage.objects import update_object
from runtime.output import planned_parameters
from storage.catalog import ensure_tool, load_resources, resolve_tools
from storage.database import connect, encode_json
from storage.conversations import record_failure, update_request
from storage.operations import (
    create_operation, list_operations, remove_operation, update_operation,
)

from .interaction import ask_parameters, missing_parameters, reply, run_batch
from .information import PreviewError, build_information, inspect_objects, table_contents, operation_info, object_info
from .notices import notice
from .replay import replay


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

    for tid in list(requested["tasks"]):
        requested["tasks"].update(task_chain(context.get("parents", {}), tid))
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


def completed_call(tool, params, outputs, aliases):
    """按实际参数及稳定对象引用比较调用，忽略自动生成的目录和关键字顺序。"""
    values = planned_parameters(tool, params, outputs or ())
    def canonical(ref):
        return {**ref, "ref": aliases.get(ref["ref"], ref["ref"])}
    return json.dumps(map_references(values, canonical), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def reuse_context(context, targets, edits):
    """沿实际输入引用传播改参影响。临时值无文件可供下批复用。"""
    saved, aliases = {}, {}
    for obj in context["objects"].values():
        if obj["task_id"] not in targets:
            continue
        props = obj["properties"]
        source = props.get("source") or []
        if not source:
            continue
        producer = props.get("modified_by") or source[0]
        saved.setdefault(producer, []).append(obj["id"])
        if len(source) == 1 and "modified_by" not in props:
            aliases[source[0]] = obj["id"]
    changed = set(edits)
    reusable = {}
    for tid in targets:
        for op in context["plans"][tid]:
            oid = op["id"]
            if oid in changed or not changed.isdisjoint(input_ids(op["parameters"])):
                changed.add(oid)
                changed.update(saved.get(oid, ()))
            elif op.get("can_replan") or (op["status"] == "completed" and (op.get("save", True) or oid in saved)):
                reusable.setdefault(op["tool_id"], []).append((op, saved.get(oid, [])))
    context["reuse"] = reusable, aliases
    return changed


def check_reuse(context, tool_id, params, declared):
    reusable, aliases = context.get("reuse", ({}, {}))
    if tool_id in reusable:
        tool = context["tools"][tool_id]
        proposed = completed_call(tool, params, declared, aliases)
        for done, saved in reusable[tool_id]:
            if proposed == completed_call(tool, done["parameters"], done.get("outputs"), aliases):
                if done["status"] == "failed":
                    raise ValueError("不能原样重复失败调用，请调整计划或说明未完成项。")
                raise ValueError(f"操作 {done['id']} 已完成，请引用已有成果 {saved}，不要重复提交")


def repair_plan(db, cid, task, planned, context):
    """有效修正才续接。沿用已有成果和操作历史，原失败批次不变。"""
    mid = context["current"]["id"]
    stage = create_task(db, cid, mid, summary=task["summary"], reply_language=task["reply_language"])
    tid = stage["id"]
    context["plans"][tid] = []
    try:
        ops = save_operations(db, tid, planned, context)
        if not context.get("web"):
            db.execute("UPDATE messages SET request=coalesce(request,'{}') WHERE id=?", (mid,))
        update_request(db, cid, mid, target=tid, recovered_from=task["id"])
    except Exception:
        context["plans"].pop(tid)
        raise
    stage.update(messages=[mid], operations=[])
    context["parents"][tid] = task["id"]
    context["tasks"][tid] = stage
    context["recovered"] = True
    return stage, ops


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
        if item.id is not None and item.id not in pending:
            raise ValueError("只可修改待执行操作，已完成的操作请引用其成果 UUID")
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
        if item.purpose is not None or item.parameters is not None:
            options["purpose"] = (item.purpose or "").strip() or None
        for key in ("save_inputs", "outputs"):
            value = getattr(item, key)
            if value is not None:
                options[key] = [v.model_dump() for v in value] if key == "outputs" else value
            elif op and op["tool_id"] != tool_id:
                options[key] = None
        effective = (op or {}) | options
        check_reuse(context, tool_id, params, effective.get("outputs"))
        for key in effective.get("save_inputs") or ():
            if isinstance(params.get(key), dict) and params[key].get("ask") is True:
                continue
            if key not in params or not list(input_ids(params[key])):
                raise ValueError(f"save_inputs 需要输入引用：{key}")
        for output in effective.get("outputs") or ():
            key = output["parameter"]
            if isinstance(params.get(key), dict) and params[key].get("ask") is True:
                continue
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
    """每个请求只保留一段模型上下文。补参从执行处进入，查阅或继续时加载指定任务。"""
    cid = conversation["id"]
    current = context["current"]
    task = context["tasks"].get(task_id)
    bound = task is not None or bool(current.get("query"))
    language = task.get("reply_language") if task else None
    catalog, initial = initial_information(context)
    session = Session(client, model, catalog)
    selected = {kind: set() for kind in ("tools", "resources", "objects", "tasks", "tables")}
    sent_messages = {m["id"] for m in initial["messages"]}
    parents = context.get("parents", {})
    def task_outputs(tid):
        ids = set(task_chain(parents, tid)) if tid else set()
        return [obj for obj in context["objects"].values() if obj["task_id"] in ids]

    outputs = task_outputs(task_id)
    last_request = last_batch = None
    ran = False
    info, images = {}, {}

    def finish(text, decision=None, failure=None):
        with connect(root) as db:
            if task_id and current.get("query") not in ("ask", "present"):
                for caption in getattr(decision, "captions", None) or ():
                    obj = context["objects"].get(caption.id)
                    if obj and obj["task_id"] in targets and caption.title.strip():
                        update_object(db, cid, caption.id, properties={"display_name": caption.title.strip()})
            choices = getattr(decision, "clarification", None)
            if choices is not None:
                choices = list(dict.fromkeys(v.strip() for v in choices if v.strip()))
            result = reply(db, cid, task, text, current=current, outputs=outputs, clarification=choices,
                         complete=bool(decision and choices is None and (decision.task_complete or
                                       (current.get("query") == "summary" and current.get("variant_of")))),
                         summary=decision.task_summary if decision else None,
                         downloads=decision.downloads if decision else (),
                         display=decision.display if decision else (),
                         result_title=decision.result_title if decision and outputs else None,
                         result_summary=decision.result_summary if decision and outputs else None)

            if failure and current.get("id"):
                update_request(db, cid, current["id"], state="failed", error=failure,
                               query="summary" if task["status"] == "failed" else current.get("query"))
            return result

    def inspect(selection):
        values, delta, unavailable = prepare_information(
            root, conversation, context, selected, selection, task_id)
        relevant = [o for o in context["objects"].values() if o["task_id"] in delta["tasks"]
                    or (o["id"] in delta["objects"] and o["task_id"] in targets)]
        errors = [(k, v) for k, v in values.items() if isinstance(v, PreviewError)]
        if errors and context.get("web"):
            with connect(root) as db:
                for key, error in errors:
                    record_failure(db, cid, current["id"], error.code, "inspection", optional=True,
                                   object_id=key, **{k: error[k] for k in ("errno", "reason") if k in error})
        data = build_information(context, delta, values, task_id, relevant)
        data["messages"] = [m for m in data["messages"] if m["id"] not in sent_messages]
        sent_messages.update(m["id"] for m in data["messages"])
        if unavailable:
            data["unavailable_tools"] = unavailable
        return data, {k:v for k,v in values.items() if isinstance(v, tuple)}

    targets = []
    protected = []
    edits = current.get("edits") or {}
    variant = current.get("variant_of")
    if task:
        targets = task_chain(parents, task_id)
        previous = task_chain(parents, variant) if variant else []
        data, images = inspect(Details(tools=[], objects=[], resources=[], tasks=previous + targets))
        if not current.get("query"):
            protected = (previous if edits else []) + targets
            changed = reuse_context(context, protected, edits)
            if edits:
                data["affected"] = sorted(changed)
        initial["target"] = data
    if operations is not None:
        initial["task"] = task["summary"]
        # 补参可能使原本不同的计划与已有成果完全相同，此时交回规划，不执行重复批次。
        try:
            for op in operations:
                check_reuse(context, op["tool_id"], op["parameters"], op.get("outputs"))
        except ValueError as error:
            operations = None
            info = {"error": str(error), "executed": False}
    batches = None
    if task and operations is None and not current.get("query"):
        plan = context["plans"][task_id]
        source = current.get("resume_from")
        if not plan and variant:
            batches = replay(root, context, task_id, previous, edits)
        elif not plan and source and source != task_id and context["tasks"][source]["status"] == "canceled":
            batches = replay(root, context, task_id, targets[:-1], {}, resume=True)
        elif source and plan:
            operations = [op for op in plan if op["status"] == "pending"] or None
        if batches:
            operations = next(batches, None)
    confirmed = operations if current.get("parameter_submission") else None
    repair = None
    conflict = False
    replayed, previews = [], {}
    while True:
        if operations is not None:
            review = context.get("web") and not (variant or batches) and operations is not confirmed
            missing = missing_parameters(operations, context["tools"], review=review)
            if missing:
                return ask_parameters(root, conversation, task, operations, missing,
                                      context["objects"], context["loaded"], current=current)
            values = {}
            fresh = run_batch(root, conversation, task, operations, context, values)
            selected["tables"].update(k for k, v in values.items()
                                      if isinstance(v, dict) and "preview_csv" in v)
            outputs.extend(fresh)
            repair = None
            if task["status"] == "failed" and not (variant or batches or context.get("recovered")):
                failures = [op for op in operations if op["status"] == "failed"]
                if len(failures) == 1 and failures[0].get("can_replan"):
                    repair = failures[0]
                    protected = targets
            if protected:
                reuse_context(context, protected, edits)
            info = {"status": task["status"],
                    "operations": [operation_info(o, context["tools"]) for o in operations],
                    "outputs": [object_info(o, values) for o in fresh]}
            ran = True
            operations = None
            if batches:
                replayed.extend(info["operations"])
                previews.update(values)
                if task["status"] != "failed":
                    operations = next(batches, None)
                    if operations:
                        continue
                info["operations"] = replayed
                info["outputs"] = [object_info(o, previews) for o in outputs]
                batches = None
                if variant and context["tasks"][variant]["status"] == "completed":
                    current["query"] = "summary"
                    with connect(root) as db:
                        update_request(db, cid, current["id"], query="summary")

        if ran and task["status"] == "failed":
            info["can_replan"] = repair is not None
        if bound:
            info.update(current_task_id=task_id, reply_language=language, query=current.get("query"))
        try:
            decision = session.decide(initial | info if initial else info, images)
            initial, images = {}, {}
            if decision.operations and (current.get("query") or
                                        (ran and task["status"] == "failed" and not repair)):
                if conflict or current.get("query") in ("ask", "present"):
                    raise DecisionError("当前阶段只可查阅和答复，不能提交计算。")
                info = {"error": "当前阶段不能继续计算，请用已有成果答复并说明未完成项。", "executed": False}
                conflict = True
                continue
        except Exception as error:
            if context.get("web"):
                detail = {}
                if isinstance(getattr(error, "status_code", None), int):
                    detail["http"] = error.status_code
                if error.__cause__:
                    detail["cause"] = type(error.__cause__).__name__
                if isinstance(error, IncompleteResponse):
                    detail["reason"] = "incomplete"
                elif isinstance(error, DecisionError):
                    detail.update(reason="decision", detail=str(error))
                elif isinstance(error, ValueError):
                    detail["reason"] = "parse"
                    if isinstance(error, ValidationError):
                        issue = next(iter(error.errors(include_input=False, include_context=False)), None)
                        if issue:
                            detail["detail"] = issue["type"]
                stage = "review" if ran or current.get("query") == "summary" else "modelRequest"
                with connect(root) as db:
                    record_failure(db, cid, current["id"], type(error).__name__, stage, **detail)
            # 保留待继续的原任务，重试只重新进入模型决策。
            if not ran or (context.get("web") and task["status"] == "pending"):
                raise
            logging.getLogger(__name__).exception("Model request failed after execution")
            text = notice(language, "incomplete")
            if task["status"] == "failed":
                failed = next(o for o in context["plans"][task_id] if o["status"] == "failed")
                text = notice(language, "failed").format(tool=context["tools"][failed["tool_id"]]["name"])
            if outputs:
                text += " " + notice(language, "saved")
            return {**finish(text, failure=type(error).__name__), "summary_error": type(error).__name__}

        if not bound:
            direct_new = decision.action == "new" and decision.task_id is None and decision.operations
            task, language = bind_task(root, cid, context, decision)
            task_id = task["id"] if task else None
            bound = True
            if decision.action == "continue":
                targets = task_chain(parents, task_id)
                with connect(root) as db:
                    for tid in targets:
                        if tid not in context["plans"]:
                            context["plans"][tid] = list_operations(db, tid)
                protected = targets
                reuse_context(context, protected, edits)
            if direct_new:
                # 新任务的目标和操作已经在本次模型上下文中，无历史证据需要自动补发。
                selected["tasks"].add(task_id)
            targets = task_chain(parents, task_id) if task else []
            outputs = task_outputs(task_id)
        if decision.message is not None:
            return finish(decision.message, decision)

        # 操作 ID 也属于修改内容。被拒绝的提交不能占用已执行批次的位置。
        request = decision.more or decision.operations
        if request == last_request or request == last_batch:
            return finish(notice(language, "no_more" if decision.more else "repeated"))
        last_request = request
        try:
            if decision.more:
                info, images = inspect(decision.more)
                continue
            if not task or (task["status"] != "pending" and repair is None):
                raise ValueError("科研操作需要待执行任务，重跑请先复制原任务")
            with connect(root) as db:
                missing = resolve_tools(db, context, [op.tool for op in decision.operations])
                if missing:
                    info = {"unavailable_tools": missing}
                    continue
                if task_id not in context["plans"]:
                    context["plans"][task_id] = list_operations(db, task_id)
                if repair is None:
                    operations = save_operations(db, task_id, decision.operations, context)
                else:
                    task, operations = repair_plan(db, cid, task, decision.operations, context)
                    task_id = task["id"]
                    targets = protected = task_chain(parents, task_id)
                    selected["tasks"].add(task_id)
                    repair = None
            last_batch = decision.operations
        except (ValueError, LookupError, ImportError, AttributeError) as error:
            # 此处只反馈提交错误，未启动计算。
            info = {"error": str(error), "executed": False,
                    "available_outputs": [o["id"] for o in outputs]}
