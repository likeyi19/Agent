"""对话入口。自然语言进入第一轮，确定性填参直接继续待执行操作。"""

import json
from functools import partial
from pathlib import Path

from storage.conversations import get_conversation
from storage.database import connect, encode_json, initialize

from .interaction import supply_parameters
from .first_turn import first_turn, read_context
from .second_turn import second_turn


def create_agent(config_path=Path(__file__).resolve().parents[1] / "config.json"):
    """启动时读取一次配置，返回复用同一个 OpenAI 客户端的消息入口。"""
    from openai import OpenAI

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    client = OpenAI(base_url="https://api.openai.com/v1", max_retries=0)
    model = {
        "model": config["model"],
        "reasoning": {"effort": config["reasoning_effort"]},
    }
    root = Path(config["data_root"])
    initialize(root)
    return partial(handle_message, client, model, root)


def handle_message(client, model, data_root, user_id, conversation_id, content="",
                   attachments=None, *, task_id=None, answers=None, preloaded=None):
    """提交消息或结构化参数。preloaded 仅供同一项交互在服务端复用内存。"""
    decision = operations = None
    direct = answers is not None and not content.strip() and not attachments
    with connect(data_root) as db:
        conversation = get_conversation(db, user_id, conversation_id)
        if conversation is None:
            raise LookupError("当前用户没有此对话")
        if direct:
            context = read_context(db, conversation_id)
            operations = supply_parameters(db, context, task_id, answers)

    if not direct:
        if answers is not None:
            content = f"任务 {task_id} 的参数选择 {encode_json(answers)}\n{content}"
        decision, context = first_turn(client, model, data_root, conversation_id, content, attachments)
        if decision.message is not None:
            return context["reply"]
        task_id = decision.task_id

    if preloaded is not None:
        context["loaded"] = preloaded
    return second_turn(
        client, model, data_root, conversation, task_id, context,
        decision=decision, operations=operations,
    )
