"""当前请求的科研概览。"""
from collections import defaultdict

from pydantic import BaseModel, ConfigDict

from runtime.functions import available_names


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Details(Model):
    tools: list[str]
    objects: list[str]
    resources: list[str]
    tasks: list[str]
    tables: list[str] | None = None


def fields(record, *names):
    return {key: record[key] for key in names if key in record}


def overview(context):
    return {
        "tools": [[tool["name"], tool["summary"]] for tool in context["tool_overview"]],
        "resources": [
            [row["id"], row["type"], row["format"], row["summary"]]
            for row in context["resources"].values()
        ],
        "objects": [
            {
                **fields(row, "id", "name", "type", "format", "task_id"),
                "properties": {k: v for k, v in row["properties"].items() if k not in ("source", "matrices", "csv_schema", "obs_index", "var_index") and v != []},
            }
            for row in context["objects"].values()
        ],
        "tasks": [
            fields(row, "id", "status", "summary")
            | ({"resume_from": context["parents"][row["id"]]} if row["id"] in context.get("parents", {}) else {})
            | ({"result_title": row["result_title"]} if row.get("result_title") else {})
            | ({"reply_language": row["reply_language"]} if row.get("reply_language") else {})
            for row in context["tasks"].values()
        ],
    }


def previous_messages(messages):
    """上一条用户消息及其后的回复。"""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            return messages[i:]
    return []


def initial_information(context):
    info = overview(context)
    modules = defaultdict(list)
    described = []
    names = set(available_names())
    for name, summary in info.pop("tools"):
        if summary and name not in names:
            described.append([name, summary])
        else:
            names.add(name)
    for name in sorted(names):
        module, _, member = name.rpartition(".")
        modules[module].append(member)
    catalog = {"tools": described, "modules": modules, "resources": info.pop("resources")}
    info.update(messages=previous_messages(context["messages"]), current=context["current"])
    return catalog, info
