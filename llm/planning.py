"""科研问答与操作规划。"""

from typing import Literal

from typing_extensions import TypeAliasType

from .prompts.plan import PLAN
from .selection import Details, Model, ask


class Reference(Model):
    ref: str | int
    field: str | None
    key: str | int | None
    parameter: str | None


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


class Argument(Parameter):
    value: Value | Ask


class Operation(Model):
    id: str | None
    tool: str
    parameters: list[Argument] | None


class Plan(Model):
    message: str | None
    operations: list[Operation]
    more: Details | None
    task_complete: bool
    task_summary: str | None
    downloads: list[str]
    display: list[str]


def parameter_values(parameters, operation_ids, definitions=None, objects=None):
    """将 LLM 返回的参数转换为 runtime 使用的参数字典。"""

    def convert(value):
        if isinstance(value, Ask):
            return value.model_dump()

        if isinstance(value, Reference):
            reference = value.model_dump(exclude_none=True)

            if isinstance(value.ref, int):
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


def plan(client, model, information):
    """根据详细科研信息回答用户或制定操作计划。"""

    result = ask(client, model, PLAN, information, Plan)
    if sum((result.message is not None, bool(result.operations), result.more is not None)) != 1:
        raise ValueError("应返回回复、科研计划或进一步的信息选择")
    return result
