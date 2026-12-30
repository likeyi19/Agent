"""对话入口。自然语言自主决策，确定性填参直接继续待执行操作。"""

import os
from functools import partial

from storage.config import DEFAULT_CONFIG, DEFAULT_MODEL, OPENAI_MODELS, load_config, model_options
from llm.selection import fields
from storage.conversations import append_message, get_conversation
from storage.database import connect, encode_json, initialize

from .interaction import supply_parameters
from .context import read_context
from .research import research


def create_agent(config_path=DEFAULT_CONFIG):
    """启动时读取一次配置，返回复用同一个 OpenAI 客户端的消息入口。"""
    from openai import OpenAI

    config = load_config(config_path)
    client = OpenAI(base_url="https://api.openai.com/v1", api_key=config.get("openai_api_key") or None)
    name = config.get("model") or DEFAULT_MODEL
    effort = config.get("reasoning_effort")
    if not effort and name in OPENAI_MODELS:
        effort = OPENAI_MODELS[name][1]
    model = model_options(name, effort)
    root = config["data_root"]
    os.environ.setdefault("AGENT_RUNTIME_DIR", str(root / "runtimes"))
    initialize(root)
    return partial(handle_message, client, model, root)


def handle_message(client, model, data_root, user_id, conversation_id, content="",
                   attachments=None, *, task_id=None, answers=None, preloaded=None, message_id=None, query=None, resume_from=None):
    """单独指定 task_id 表示只询问该任务。带 answers 时用于补参。"""
    direct = answers is not None and not content.strip() and not attachments
    operations = None
    with connect(data_root) as db:
        conversation = get_conversation(db, user_id, conversation_id)
        if conversation is None:
            raise LookupError("当前用户没有此对话")
        context = read_context(db, conversation_id, message_id)
        current = None
        if message_id:
            context["web"] = True
            messages = context["messages"]
            index = next(i for i, m in enumerate(messages) if m["id"] == message_id)
            current = messages[index]
            request = db.execute("SELECT request FROM messages WHERE id=?", (message_id,)).fetchone()
            from storage.database import decode_json
            request = decode_json(request[0]) or {}
            del messages[index:]
        if task_id is not None and task_id not in context["tasks"]:
            raise LookupError("当前对话中没有指定任务")
        if direct:
            operations = supply_parameters(db, context, task_id, answers, current)
        else:
            if answers is not None:
                content += "\n" + encode_json(dict(task_id=task_id, answers=answers))
                task_id = None
            if current is None:
                current = append_message(db, conversation_id, "user", content, attachments)
                if task_id is not None:
                    query = "ask"
            context["current"] = fields(current, "id", "role", "content", "attachments")
            if query:
                context["current"].update(task_id=task_id, query=query)
    if message_id and task_id and not context["current"].get("content"):
        context["current"]["content"] = context["tasks"][task_id].get("summary") or ""
    if message_id and task_id and not query:
        if request.get("recovered_from"):
            context["current"]["resume_from"] = request["recovered_from"]
            context["recovered"] = True
        elif request.get("variant_of"):
            context["current"].update(variant_of=request["variant_of"], edits=request.get("edits") or {})
        elif request.get("clarification_id"):
            context["current"]["clarification_answer"] = True
        elif not direct:
            context["current"]["resume_from"] = resume_from or task_id
    if preloaded is not None:
        context["loaded"] = preloaded
    return research(client, model, data_root, conversation, context, task_id, operations)
