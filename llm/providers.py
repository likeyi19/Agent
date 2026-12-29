"""Adapt configured Chat Completions endpoints to the existing structured planning call."""
from types import SimpleNamespace


class ChatProvider:
    structured_chat = True
    def __init__(self, connection):
        self.connection = connection
        self.responses = self

    def parse(self, *, input, text_format, model, store, reasoning=None):
        messages = []
        for item in input:
            content = item["content"]
            if isinstance(content, list):
                content = [
                    {"type": "text", "text": part["text"]} if part["type"] == "input_text"
                    else {"type": "image_url", "image_url": {"url": part["image_url"]}}
                    for part in content
                ]
            messages.append(dict(role="system" if item["role"] == "developer" else item["role"], content=content))
        options = {"reasoning_effort": reasoning["effort"]} if reasoning else {}
        response = self.connection.chat.completions.parse(
            model=model, messages=messages, response_format=text_format, **options
        )
        choice = response.choices[0]
        if choice.message.refusal:
            raise RuntimeError(choice.message.refusal)
        return SimpleNamespace(output_parsed=choice.message.parsed,
                               status="completed" if choice.finish_reason == "stop" else choice.finish_reason)
