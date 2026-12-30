"""科研问答与操作规划。"""

from typing import Literal

from typing_extensions import TypeAliasType

from .selection import Details, Model


class Reference(Model):
    ref: str | int
    field: str | None
    key: str | int | None
    parameter: str | None
    as_path: bool | None = None


class MappingValue(Model):
    entries: list["Parameter"]


Value = TypeAliasType(
    "Value",
    str | int | float | bool | None
    | Reference
    | MappingValue
    | list["Value"],
)


class Parameter(Model):
    name: str
    value: Value


MappingValue.model_rebuild()


class Ask(Model):
    ask: Literal[True]
    question: str | None = None
    choices: list[Parameter] | None = None
    group: str | None = None


class Argument(Parameter):
    value: Value | Ask


class Output(Model):
    parameter: str
    directory: bool


class Operation(Model):
    id: str | None
    tool: str
    parameters: list[Argument] | None
    purpose: str | None = None
    save: bool | None = None
    save_inputs: list[str] | None = None
    outputs: list[Output] | None = None


class Intent(Model):
    action: Literal["new", "continue", "ask", "present"] | None = None
    task_id: str | None = None
    reply_language: str | None = None
    task_summary: str | None = None


class Inspect(Intent):
    more: Details


class Execute(Intent):
    operations: list[Operation]


class Caption(Model):
    id: str
    title: str


class Result(Intent):
    captions: list[Caption] | None = None
    clarification: list[str] | None = None
    result_title: str | None = None
    result_summary: str | None = None


class Answer(Result):
    message: str
    task_complete: bool
    downloads: list[str]
    display: list[str]


class Plan(Result):
    message: str | None
    operations: list[Operation]
    more: Details | None
    task_complete: bool
    downloads: list[str]
    display: list[str]


def parameter_values(parameters, operation_ids, definitions=None, objects=None):
    """将 LLM 返回的参数转换为 runtime 使用的参数字典。"""

    def convert(value):
        if isinstance(value, Ask):
            ask = value.model_dump(exclude_none=True, exclude={"choices"})
            if value.choices:
                ask["choices"] = parameter_values(value.choices, operation_ids)
            return ask

        if isinstance(value, Reference):
            reference = value.model_dump(exclude_none=True)

            if not value.as_path:
                reference.pop("as_path", None)
            if isinstance(value.ref, int):
                if value.ref not in operation_ids:
                    raise ValueError("同批引用必须指向排在前面的操作")
                reference["ref"] = operation_ids[value.ref]

            return reference

        if isinstance(value, MappingValue):
            return parameter_values(value.entries, operation_ids)

        if isinstance(value, list):
            return [convert(item) for item in value]

        return value

    result = {}

    for parameter in parameters:
        if parameter.name in result:
            raise ValueError(f"重复参数：{parameter.name}")

        value = convert(parameter.value)
        # 只修正明确指向同类型对象的顶层参数，保留合法字符串和字典成员。
        if isinstance(value, str) and definitions and objects and value in objects:
            types = definitions.get(parameter.name, {}).get("type", [])
            if isinstance(types, str):
                types = [types]
            if "string" not in types and objects[value]["type"] in types:
                value = {"ref": value}
        result[parameter.name] = value

    return result

