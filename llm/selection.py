"""第一轮选择和两轮共用的信息格式。"""

from pydantic import BaseModel, ConfigDict

from storage.database import encode_json
from .prompts.select import SELECT


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Details(Model):
    tools: list[str]
    objects: list[str]
    resources: list[str]
    tasks: list[str]


class Selection(Details):
    message: str | None
    task_complete: bool
    new_task: bool
    task_id: str | None
    task_summary: str | None


def ask(client, model, prompt, information, schema, *, catalog=None):
    options = {"model": model} if isinstance(model, str) else model
    messages = [{"role": "developer", "content": prompt}]
    if catalog is not None:
        # 固定清单单独结束，变化的会话信息放在缓存断点之后。
        messages.append({"role": "user", "content": [{
            "type": "input_text", "text": encode_json(catalog),
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }]})
    messages.append({"role": "user", "content": encode_json(information)})
    response = client.responses.parse(
        **options, store=False, text_format=schema, input=messages,
    )
    result = response.output_parsed
    if response.status != "completed" or result is None:
        raise RuntimeError(f"未取得结构化回复（{response.status}）")
    if result.message is not None and not result.message.strip():
        raise ValueError("回复内容不能为空")
    return result


def fields(record, *names):
    return {key: record[key] for key in names if key in record}


def overview(context, exclude=None):
    """补看清单时只列出未选中的记录，不再附带整段对话。"""
    def remaining(kind):
        selected = exclude[kind] if exclude else ()
        return (row for key, row in context[kind].items() if key not in selected)

    return {
        "tools": [[tool["name"], tool["summary"]] for tool in remaining("tools")],
        "resources": [
            [row["id"], row["type"], row["format"], row["summary"]]
            for row in remaining("resources")
        ],
        "objects": [
            {
                **fields(row, "id", "name", "type", "format", "task_id"),
                "properties": {k: v for k, v in row["properties"].items() if k != "source" and v != []},
            }
            for row in remaining("objects")
        ],
        "tasks": [
            fields(row, "id", "status", "summary") for row in remaining("tasks")
        ],
    }


def previous_messages(messages):
    """上一条用户消息及其后的回复。"""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            return messages[i:]
    return []


def select(client, model, context):
    info = overview(context)
    catalog = {key: info.pop(key) for key in ("tools", "resources")}
    info.update(messages=previous_messages(context["messages"]), current=context["current"])
    return ask(client, model, SELECT, info, Selection, catalog=catalog)
