"""原生科研函数调用。"""
from pkgutil import resolve_name

from .functions import arguments


def invoke(tool, parameters):
    function = resolve_name(tool["name"])
    args, kwargs = arguments(function, parameters, definitions=tool.get("parameters"))
    return function(*args, **kwargs)
