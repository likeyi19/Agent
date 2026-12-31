"""规划完成和用户直接补参共用同一条执行路径。"""

from math import prod

from catalog import tools as tool_index
from llm.selection import fields
from runtime.execute import execute_task
from runtime.inputs import input_ids
from runtime.output import automatic_parameters
from science.formats.properties import FIELD_GROUPS, result_value
from storage.catalog import load_tools
from storage.conversations import append_message, update_request
from storage.database import connect, encode_json
from storage.operations import list_operations, update_operation
from storage.tasks import add_task_messages, update_task

from .information import inspect_objects, table_contents
from .notices import notice


def reply(db, cid, task, text, *, current=None, complete=False, summary=None,
          outputs=(), downloads=(), display=(), result_title=None, result_summary=None, clarification=None):
    """查阅只追加问答。明确要求再次交付时，才把已选成果附到消息。"""
    query = current and current.get("query")
    if query in ("ask", "present"):
        selected = set(downloads) | set(display) if query == "present" else set()
        outputs = [obj for obj in outputs if obj["id"] in selected]
    message = append_message(db, cid, "assistant", text, [o["id"] for o in outputs],
                             downloads=downloads, display=display)
    if task and query in ("ask", "present"):
        add_task_messages(db, task, [current["id"], message["id"]])
    elif task:
        add_task_messages(db, task, message["id"])
        finished = complete and task["status"] == "pending" and not any(
            status == "pending" for _, status in task["operations"]
        )
        if finished or result_title or result_summary or (summary and summary != task["summary"]):
            update_task(db, cid, task["id"], "completed" if finished else None, summary=summary or None,
                        result_title=(result_title or "").strip() or None,
                        result_summary=(result_summary or "").strip() or None)
    if current and current.get("id"):
        update_request(db, cid, current["id"], state="completed", reply=message["id"],
                       error=None, clarification=clarification)
    result = {"task_id": task["id"] if task else None, "message": message}
    if clarification is not None:
        result["clarification"] = clarification
    if outputs:
        result["outputs"] = outputs
    return result


# 只在清单标注的耗时操作上展示实际支持的运行参数。
RUN_SETTINGS = {"device", "internal_batch_size", "n_steps", "warmup_epochs", "steps", "epochs", "batch_size", "max_length", "max_tokens", "seed",
                "learning_rate", "classifier_learning_rate", "warmup_steps", "log_steps", "save_steps"}


def missing_parameters(operations, tools, *, review=False):
    """省略和显式传入 null、false、0 含义不同。"""
    missing = {}
    for op in operations:
        tool = tools[op["tool_id"]]
        params = op["parameters"]
        automatic = automatic_parameters(tool)
        confirm = review and tool_index().get(tool["name"], {}).get("review")
        defaults = {}
        if confirm and "steps" in tool["parameters"]:
            from science.models import review_defaults
            defaults = review_defaults(confirm, params)
        requested = {k: v for k, v in params.items() if isinstance(v, dict)
                     and v.get("ask") is True and v.keys() <= {"ask", "question", "choices", "group"}}
        for name in requested:
            if name not in tool["parameters"] or name in automatic:
                raise ValueError(f"不可交给用户填写的参数：{name}")
        for name, definition in tool["parameters"].items():
            required = definition.get("required") and "default" not in definition
            if name not in requested and (name in params or name in automatic or not required):
                value = params.get(name, definition.get("default"))
                if confirm and name in RUN_SETTINGS and not isinstance(value, (dict, list)):
                    if value is None:
                        value = defaults.get(name)
                    missing[op["id"], name] = dict(operation_id=op["id"], tool=tool["name"],
                        name=name, definition=definition, initial=value)
                continue
            item = {
                "operation_id": op["id"], "tool": tool["name"],
                "name": name, "definition": definition,
            }
            ask = requested.get(name, {})
            if ask.get("question"):
                item["question"] = ask["question"]
            if ask.get("choices"):
                item["choices"] = list(ask["choices"])
                item["bound"] = True
                if ask.get("group"):
                    item["group"] = ask["group"]
            elif definition.get("choices"):
                item["choices"] = definition["choices"]
            elif definition.get("type") == "boolean":
                item["choices"] = [True, False]
            missing[op["id"], name] = item
    return missing


def parameter_form(operations, missing, load_inputs):
    """首次提问和重新打开会话共用同一份表单结构，字段按输入对象分组。"""
    need_fields = {op_id for (op_id, _), item in missing.items() if "choices" not in item and "initial" not in item}
    refs = {
        op["id"]: list(dict.fromkeys(input_ids(op["parameters"])))
        for op in operations if op["id"] in need_fields
    }
    ids = list(dict.fromkeys(key for group in refs.values() for key in group))
    objects = load_inputs(ids) if ids else {}
    groups = {}
    for key, obj in objects.items():
        options = fields(obj["properties"], *FIELD_GROUPS)
        groups[key] = {"name": obj["name"], "fields": {
            k: v for k, v in options.items() if isinstance(v, list) and v
        }}
    questions, review = {}, {}
    for key, item in missing.items():
        op_id = key[0]
        if "initial" in item:
            review.setdefault(op_id, {"fields": []})["fields"].append(item)
        else:
            if "choices" not in item:
                item["inputs"] = [k for k in refs[op_id] if k in groups]
            questions.setdefault(question_key(key, item), item)
    form = {"missing": list(questions.values()), "inputs": groups}
    if review:
        form["review"] = list(review.values())
    return form


def question_key(key, item):
    if item.get("group"):
        return item["group"], frozenset(item["choices"])
    return key


def ask_parameters(data_root, conversation, task, operations, missing, objects, loaded, current=None):
    def load_inputs(ids):
        keys = [key for key in ids if key in objects]
        inspect_objects(data_root, conversation, objects, keys, loaded)
        return {key: objects[key] for key in keys}

    form = parameter_form(operations, missing, load_inputs)
    lines = []
    for item in form["missing"]:
        desc = item.get("question", "")
        if not desc and (task.get("reply_language") or "").startswith("zh"):
            desc = item["definition"].get("description", "")
        line = desc if item.get("question") else f"{item['tool']}  {item['name']}  {desc}".rstrip()
        if line not in lines:
            lines.append(line)

    if form.get("review"):
        lines.insert(0, notice(task.get("reply_language"), "review"))
    elif not all(item.get("question") for item in missing.values()):
        lines.insert(0, notice(task.get("reply_language"), "parameters"))
    with connect(data_root) as db:
        result = reply(db, conversation["id"], task, "\n".join(lines), current=current)
    return {**result, **form}


def supply_parameters(db, context, task_id, answers, current=None):
    """将补充或确认的参数绑定回待执行操作，保留省略的原生默认值。"""
    task = context["tasks"].get(task_id)
    if not task or task["status"] != "pending":
        raise ValueError("没有可补参的待执行任务")
    plan = list_operations(db, task_id)
    context["plans"][task_id] = plan
    operations = [op for op in plan if op["status"] == "pending"]
    by_id = {op["id"]: op for op in operations}
    tools = load_tools(db, list({op["tool_id"] for op in operations}))
    context["tools"].update(tools)
    missing = missing_parameters(operations, tools, review=context.get("web"))
    lines = []
    supplied = {}
    for op_id, values in answers.items():
        for name, value in values.items():
            key = op_id, name
            if key not in missing:
                raise ValueError(f"当前没有要求补充 {name}")
            supplied[question_key(key, missing[key])] = value
    changed = set()
    for key, item in missing.items():
        group = question_key(key, item)
        if group not in supplied:
            continue
        op_id, name = key
        params = by_id[op_id]["parameters"]
        value = supplied[group]
        if item.get("bound"):
            value = params[name]["choices"][value]
        if "initial" in item and value is None and item["initial"] is None:
            continue
        if "initial" not in item or value != item["initial"]:
            params[name] = value
            changed.add(op_id)
        lines.append(f"{item['tool']}  {name} = {encode_json(value)}")
    for op_id in changed:
        update_operation(db, task_id, op_id, parameters=by_id[op_id]["parameters"])
    if not lines:
        raise ValueError("需要提供具体参数")

    if current is None:
        current = append_message(db, task["conversation_id"], "user", "\n".join(lines))
    else:
        current["content"] = "\n".join(lines)
        db.execute("UPDATE messages SET content=? WHERE id=?", (current["content"], current["id"]))
        update_request(db, task["conversation_id"], current["id"], parameters=False)
    add_task_messages(db, task, current["id"])
    task["messages"].append(current["id"])
    context["current"] = fields(current, "id", "role", "content", "attachments")
    context["current"]["parameter_submission"] = True
    return operations


def run_batch(data_root, conversation, task, operations, context, values):
    """只运行本批操作。后续按新成果 UUID 取值，原输入 UUID 仍指向原数据。"""
    loaded = {}
    outputs = execute_task(
        data_root, conversation, task["id"], operations, context["tools"],
        context["objects"], context["resources"], loaded=loaded,
        preloaded=context["loaded"], finalize=False,
    )
    if any(op["status"] == "failed" for op in operations):
        task["status"] = "failed"
    plan = context["plans"][task["id"]]
    task["operations"] = [[context["tools"][op["tool_id"]]["name"], op["status"]] for op in plan]

    small = []
    for obj in outputs:
        key = obj["id"]
        context["objects"][key] = obj
        if obj["type"] in ("table", "vector", "Index"):
            # 先看内存结果的形状，避免为了判断大小而读取文件或转换大表。
            data = context["loaded"].get(key)
            if data is not None and prod(max(1, n) for n in data.shape) <= 64:
                small.append(key)
            continue
        value = result_value(context["loaded"].get(key))
        if value is not None:
            values[key] = value
    if small:
        values.update(table_contents(data_root, conversation, context, small, budget=1024))
    return outputs
