"""原生函数签名和参数绑定。独立进程和批执行器共用，不依赖 Web 或科研包。"""
from collections.abc import Mapping, Sequence
import inspect
import json
import re
from types import UnionType
from functools import cache
from importlib import import_module
from pkgutil import resolve_name

from catalog import tools as index


def public_signature(function):
    ufunc = type(function).__name__ == "ufunc" and hasattr(function, "nin")
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        if not ufunc:
            raise
        signature = None
    # Older NumPy builds expose no signature or only (*args, **kwargs).
    if ufunc and (signature is None or all(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                                          for p in signature.parameters.values())):
        P = inspect.Parameter
        names = ["x"] if function.nin == 1 else [f"x{i+1}" for i in range(function.nin)]
        return inspect.Signature([P(n, P.POSITIONAL_ONLY) for n in names] +
                                 [P("out", P.KEYWORD_ONLY, default=None), P("kwargs", P.VAR_KEYWORD)])
    if getattr(function, '__module__', None) == 'epiagent.utils':
        signature = signature.replace(parameters=[
            p for p in signature.parameters.values() if p.name not in ('_pairs', '_observe')])
    return signature


def parameter_help(docs, name):
    match = re.search(r'(?m)^' + re.escape(name) + r'(?=\s|:|$)[^\n]*\n((?:[ \t]+[^\n]+\n?)+)', docs)
    return inspect.cleandoc(match[1]) if match else ""


def signature_metadata(fn, signature=None):
    """Describe declared types independently of the value used on omission."""
    import typing
    try:
        annotations = typing.get_type_hints(fn.__init__ if inspect.isclass(fn) else fn)
    except (NameError, TypeError, AttributeError, SyntaxError):
        # A missing optional import need not hide the other annotations.
        annotations = {}
    metadata = {}
    for key, p in (signature or public_signature(fn)).parameters.items():
        variadic = p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        item = dict(required=p.default is p.empty and not variadic)
        hint = annotations.get(key, p.annotation)
        if hint is not p.empty:
            item['annotation'] = hint if isinstance(hint, str) else inspect.formatannotation(hint)
            origin = typing.get_origin(hint)
            options = typing.get_args(hint) if origin in (typing.Union, UnionType) else (hint,)
            choices = []
            types = []
            for option in options:
                if typing.get_origin(option) is typing.Literal:
                    literals = typing.get_args(option)
                    if all(v is Ellipsis or type(v) in (int, float, str, bool, type(None)) for v in literals):
                        types.extend(type(v).__name__ for v in literals if v is not Ellipsis)
                        if Ellipsis not in literals:
                            choices.extend(literals)
                elif option is type(None):
                    item['nullable'] = True
                elif isinstance(option, str):
                    types.append(option)
                else:
                    types.append(inspect.formatannotation(option))
            if types:
                item['types'] = list(dict.fromkeys(types))
            if choices and all(typing.get_origin(o) is typing.Literal or o is type(None) for o in options):
                item['choices'] = choices
            # Editor formats are hints only, never an admission check.
            formats = {bool:'bool', int:'int', float:'float', str:'str',
                       list:'list', tuple:'list', Sequence:'list', dict:'dict', Mapping:'dict'}
            editors = [formats.get(typing.get_origin(o) or o) for o in options]
            if any(editors):
                item['editor_types'] = list(dict.fromkeys(t for t in editors if t))
        if p.default is not p.empty:
            try:
                item['default_when_omitted'] = json.loads(json.dumps(dict(p.default) if isinstance(p.default, Mapping) else p.default, allow_nan=False))
                if p.default is None:
                    item['nullable'] = True
            except (TypeError, ValueError):
                if isinstance(p.default, float):
                    item['default_label'] = str(p.default)
                elif isinstance(p.default, type):
                    item['default_label'] = inspect.formatannotation(p.default)
                else:
                    item['default_label'] = type(p.default).__name__
        metadata[key] = item
    return metadata


def arguments(function, supplied, signature=None, definitions=None):
    """只组装参数，不执行函数。不可探测的扩展函数沿用显式位置顺序。"""
    if signature is None:
        try:
            signature = public_signature(function)
        except (TypeError, ValueError):
            kwargs = supplied.copy()
            args = [kwargs.pop(k) for k, spec in (definitions or {}).items()
                    if spec.get("positional") and k in kwargs]
            return args, kwargs
    kwargs = supplied.copy()
    args = []
    params = list(signature.parameters.values())
    varargs = next((kwargs.pop(p.name) for p in params
                    if p.kind == p.VAR_POSITIONAL and p.name in kwargs), ())
    if not isinstance(varargs, (list, tuple)):
        raise TypeError("Supply positional arguments as a list or tuple")
    # 只填通往后一个显式位置实参的空位。尾部省略与传入 None 可能选择不同重载。
    last = max((i for i, p in enumerate(params)
                if p.kind == p.POSITIONAL_ONLY and p.name in kwargs), default=-1)
    for i, p in enumerate(params):
        if p.kind == p.VAR_POSITIONAL:
            args.extend(varargs)
        elif p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and i == len(args):
            if p.name in kwargs:
                args.append(kwargs.pop(p.name))
            elif i < last or varargs:
                if p.default is p.empty:
                    raise TypeError("missing positional argument: " + p.name)
                args.append(p.default)
    # 旧版 ufunc 操作把可选关键字放在 kwargs 中。
    extras = next((p.name for p in params if p.kind == p.VAR_KEYWORD),
                  "kwargs" if type(function).__name__ == "ufunc" else None)
    if extras in kwargs:
        extra = kwargs.pop(extras)
        if not isinstance(extra, dict):
            raise TypeError("Supply keyword arguments as a mapping")
        for key in kwargs.keys() & extra.keys():
            raise TypeError(f"multiple values for keyword argument '{key}'")
        kwargs.update(extra)
    return args, kwargs


ANALYSIS_PACKAGES = ("scanpy", "snapatac2", "episcanpy")
ANALYSIS_NAMESPACES = ("pp", "tl", "pl", "metrics", "get")


def public_functions(package, namespaces=("", *ANALYSIS_NAMESPACES, "utils", "logging")):
    module = import_module(package)
    found = {}
    for namespace in namespaces:
        owner = getattr(module, namespace, None) if namespace else module
        if owner is None:
            continue
        for name in dir(owner):
            if name.startswith('_'):
                continue
            value = getattr(owner, name)
            if inspect.isroutine(value) and (getattr(value, '__module__', '') or '').split('.')[0] in (package, 'scanpy' if package == 'episcanpy' else package):
                found[(namespace + '.' if namespace else '') + name] = value
    return found


@cache
def extensions(package):
    """只探索已声明的科研命名空间。其余函数以同一份索引中的完整名称为准。"""
    if package in ANALYSIS_PACKAGES:
        return public_functions(package, ANALYSIS_NAMESPACES)
    if package == "numpy":
        import numpy as np
        return {k: v for k, v in vars(np).items() if not k.startswith("_")
                and isinstance(v, np.ufunc) and v.nin in (1, 2) and v.nout == 1}
    return {}


def available_names():
    yield from (name for name, item in index().items() if "id" not in item and not item.get("native_only"))
    for member in extensions("numpy"):
        yield "numpy." + member


def discoverable(name):
    item = index().get(name)
    if item is not None:
        return "id" not in item and not item.get("native_only")
    package, _, member = name.partition(".")
    return member in extensions(package)


def standalone(name):
    """GroupBy 只在批内存在，没有单步文件输入。"""
    return not (name.startswith("pandas.") and ("GroupBy." in name or name.endswith(".groupby")))


def native_packages():
    packages = {name.partition(".")[0] for name, row in index().items()
                if "id" not in row or row.get("native")}
    return (*ANALYSIS_PACKAGES, *sorted(packages))


def native_functions(package):
    """同一索引的单步视图。模型构造器和额外公开入口只在隔离环境启用。"""
    if package in ANALYSIS_PACKAGES:
        return public_functions(package)
    found = extensions(package).copy()
    for name, row in index().items():
        owner, _, member = name.partition(".")
        if owner != package or member in found or not standalone(name):
            continue
        if "id" in row and not row.get("native"):
            continue
        try:
            found[member] = resolve_name(row.get("target", name))
        except (ImportError, AttributeError):
            continue
    return found


def interface(name, function, record=None):
    """从签名取得调用约定。索引只补科研含义、对象类型和选项。"""
    if record is None:
        record = index().get(name, {})
    hints_by_name = record.get("parameters", {})
    try:
        signature = public_signature(function)
    except (TypeError, ValueError):
        return dict(name=name, signature=None, parameters=[], limitation='Installed callable has no inspectable signature.')
    parameters = []
    docs = inspect.getdoc(function) or ''
    shared = signature_metadata(function, signature)
    if (getattr(function, '__module__', '') or '').startswith('episcanpy.') and name in ('episcanpy.pp.neighbors', 'episcanpy.tl.tsne'):
        # The wrapper supplies its own defaults but delegates the untyped keywords.
        _, namespace, method = name.split('.')
        delegated = signature_metadata(getattr(getattr(import_module('scanpy'), namespace), method))
        for key, row in shared.items():
            for k in ('types', 'annotation', 'editor_types', 'choices', 'nullable'):
                if k in delegated.get(key, {}):
                    row.setdefault(k, delegated[key][k])
    for p in signature.parameters.values():
        hints = shared[p.name]
        extra = hints_by_name.get(p.name, {})
        if p.name in ("cancel_check", "evidence_callback") and record.get("summary"):
            continue  # 运行时注入的回调不是用户参数。
        known = 'default_when_omitted' in hints
        default = hints.get('default_when_omitted')
        annotation = hints.get('annotation', '')
        if not annotation:
            documented = re.search(r'(?m)^' + re.escape(p.name) + r'[ \t]*:[ \t]*([^\n]+)', docs)
            if documented:
                annotation = documented[1].strip()
        types = hints.get('editor_types') or hints.get('types', [])
        hint = types[0] if len(types) == 1 else type(default).__name__
        kind = {'int':'integer', 'float':'number', 'bool':'boolean', 'str':'string',
                'list':'list', 'dict':'dict'}.get(hint, 'value')
        data_type = extra.get("type", kind)
        if data_type in ("string", "boolean", "integer", "number"):
            kind = data_type
        item = dict(name=p.name, kind=kind, type=data_type, annotation=annotation, required=hints['required'],
                    choices=extra.get("choices", hints.get("choices", [])),
                    parameter_kind=p.kind.name, default_known=known, default=default,
                    default_label='Required' if hints['required'] else str(p.default) if known else hints.get('default_label', 'Native default'))
        item.update({k:hints[k] for k in ('types', 'editor_types', 'nullable') if k in hints})
        if not known and 'default_label' in hints:
            item['native_default'] = hints['default_label']
        help_text = extra.get("description") or parameter_help(docs, p.name)
        if help_text:
            item['help'] = help_text
        parameters.append(item)
    return dict(name=name, signature=str(signature), parameters=parameters,
                description=docs, summary=record.get("summary") or re.split(r"\n[ \t]*\n", docs.strip(), maxsplit=1)[0], limitation=None)


def describe_function(record):
    """AI 与通用表单只取公共接口中需要的字段。"""
    name = record["name"]
    api = interface(name, resolve_name(name), record)
    if api["limitation"]:
        # 少数 C 扩展没有可读取的签名，沿用其显式位置参数约定。
        if any(p.get("positional") for p in record["parameters"].values()):
            return record
        raise ValueError(f"{name}: {api['limitation']}")
    parameters = {}
    for spec in api["parameters"]:
        item = {"required": spec["required"], "type": spec["type"]}
        if spec["default_known"]:
            item["default"] = spec["default"]
        elif "native_default" in spec:
            item["native_default"] = spec["native_default"]
        if spec["choices"]:
            item["choices"] = spec["choices"]
        description = spec.get("help") or spec["annotation"]
        if description:
            item["description"] = description
        parameters[spec["name"]] = item
    return record | {"summary": api["summary"], "parameters": parameters}
