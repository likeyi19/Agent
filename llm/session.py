"""单条用户需求的模型交互。操作和任务的长期记录仍由 storage 管理。"""
from base64 import b64encode
from functools import cache

from storage.database import encode_json
from .planning import Answer, Execute, Inspect, Plan
from .prompts.plan import PLAN


@cache
def tools():
    """Use the SDK's strict schema conversion, including recursive parameter values."""
    from openai import pydantic_function_tool
    return [
        {"type": "function", **pydantic_function_tool(cls, name=name, description=help_text)["function"]}
        for name, cls, help_text in (
            ("inspect", Inspect, "查阅实际科研工具、数据、任务和资源。"),
            ("execute", Execute, "提交一批有序的科研操作，缺少的必填参数由现有表单收集。"),
        )
    ]


def content(info, images):
    text = encode_json(info)
    if not images:
        return text
    parts = [{"type": "input_text", "text": text}]
    for key, (fmt, data) in images.items():
        parts.append({"type": "input_text", "text": f"Figure {key}"})
        parts.append({"type": "input_image", "detail": "auto",
                      "image_url": f"data:image/{fmt};base64,{b64encode(data).decode()}"})
    return parts


class Session:
    def __init__(self, client, model, catalog):
        self.client = client
        self.options = {"model": model} if isinstance(model, str) else model
        self.history = [{"role": "developer", "content": PLAN},
                        {"role": "user", "content": [{"type": "input_text", "text": encode_json(catalog),
                         "prompt_cache_breakpoint": {"mode": "explicit"}}]}]
        self.call_id = None

    def decide(self, information, images=None):
        payload = content(information, images)
        if self.call_id:
            self.history.append({"type": "function_call_output", "call_id": self.call_id, "output": payload})
        else:
            self.history.append({"role": "user", "content": payload})

        # Compatible Chat endpoints already support structured output. Keep the same decision loop.
        chat = getattr(self.client, "structured_chat", False) is True
        settings = {} if chat else {"tools": tools(), "parallel_tool_calls": False,
                                    "include": ["reasoning.encrypted_content"]}
        response = self.client.responses.parse(**self.options, **settings, store=False,
                      text_format=Plan if chat else Answer, input=list(self.history))
        if response.status != "completed":
            raise RuntimeError(f"未取得完整回复（{response.status}）")
        self.call_id = None
        if chat:
            decision = response.output_parsed
            if decision:
                self.history.append({"role": "assistant", "content": decision.model_dump_json()})
        else:
            self.history.extend(response.output)
            calls = [item for item in response.output if item.type == "function_call"]
            if calls:
                call, = calls
                self.call_id = call.call_id
                request = {"inspect": Inspect, "execute": Execute}[call.name].model_validate_json(call.arguments)
                decision = Plan.model_validate(dict(message=None, operations=[], more=None,
                      task_complete=False, downloads=[], display=[]) | request.model_dump())
            else:
                answer = response.output_parsed
                decision = Plan(**answer.model_dump(), operations=[], more=None) if answer else None
        if not decision or sum((bool(decision.operations), decision.more is not None,
                                decision.message is not None)) != 1:
            raise ValueError("应返回回复、科研计划或信息请求中的一种")
        if decision.message is not None and not decision.message.strip():
            raise ValueError("回复内容不能为空")
        return decision
