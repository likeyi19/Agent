"""原生科研函数调用。"""

from inspect import Parameter, signature
from pkgutil import resolve_name


def invoke(tool, parameters):
    """使用已经解析好的参数调用原生科研函数。"""
    function = resolve_name(tool["name"])

    try:
        definitions = signature(function).parameters.values()
    except (TypeError, ValueError):
        return function(**parameters)

    args = []
    kwargs = parameters.copy()
    extra = {}

    for index, parameter in enumerate(definitions):
        name = parameter.name

        if parameter.kind == Parameter.VAR_KEYWORD:
            extra = kwargs.pop(name, {})

        elif (
            parameter.kind in (
                Parameter.POSITIONAL_ONLY,
                Parameter.POSITIONAL_OR_KEYWORD,
            )
            and index == len(args)
        ):
            if name in kwargs:
                args.append(kwargs.pop(name))

            elif (
                parameter.kind == Parameter.POSITIONAL_ONLY
                and parameter.default is not Parameter.empty
            ):
                args.append(parameter.default)

    return function(*args, **kwargs, **extra)