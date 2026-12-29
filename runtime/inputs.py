"""科研操作的输入记录准备及参数解析。"""

from science.formats.h5ad import can_read_member, read_member
from science.formats.readers import read_data
from storage.catalog import load_resources
from storage.objects import load_objects


def is_reference(value):
    """判断是否为科研输入引用。"""
    return (
        isinstance(value, dict)
        and isinstance(value.get("ref"), str)
        and value.keys() <= {"ref", "field", "key", "parameter", "as_path"}
    )


def references(value):
    if is_reference(value):
        yield value
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from references(item)


def input_ids(value):
    """取得参数中引用的 UUID。"""
    for ref in references(value):
        yield ref["ref"]


def prepare_inputs(db, conversation_id, operations, objects, resources):
    """复用已有清单记录，批量补充缺失的对象和资源信息。"""
    pending, visited = set(), set()
    for op in operations:
        visited.add(op["id"])
        for value in op["parameters"].values():
            pending.update(input_ids(value))
    pending -= visited
    missing_resources = []
    while pending:
        visited.update(pending)
        missing = [
            ref for ref in pending if ref not in resources
            and objects.get(ref, {}).get("path") is None
            and "content" not in objects.get(ref, {})
        ]
        objects.update(load_objects(db, conversation_id, missing))
        parents = set()
        for ref in pending:
            if ref in objects:
                content = objects[ref].get("content")
                if is_reference(content):
                    parents.add(content["ref"])
            elif "path" not in resources.get(ref, {}):
                missing_resources.append(ref)
        pending = parents - visited

    resources.update(load_resources(db, missing_resources))


def make_input_resolver(
    data_root,
    directory,
    objects,
    resources,
    loaded,
    operations,
    preloaded=None,
    *, whole=None,
):
    """为当前任务创建共用的科研输入解析函数。"""
    resources_dir = data_root / "resources"
    members = {}

    def resolve_input(
        ref,
        definition=None,
        *,
        field=None,
        key=None,
        parameter=None,
        as_path=False,
    ):
        """取得实际科研对象、文件路径或内部成员。"""
        if parameter is not None:
            value = operations[ref]["parameters"][parameter]

            if key is not None:
                value = value[key]

            if isinstance(value, list):
                return [
                    str(directory / item)
                    if isinstance(item, str)
                    else item
                    for item in value
                ]

            if isinstance(value, str):
                return str(directory / value)

            return value

        record = objects.get(ref) or resources.get(ref)
        root = directory if ref in objects else resources_dir

        if as_path:
            if not record or not record.get("path") or field is not None or key is not None:
                raise ValueError("文件路径需要已有文件对象或资源")
            return str(root / record["path"])

        if field is not None or key is not None:
            if (whole is not None and ref not in whole and ref not in loaded
                    and ref not in (preloaded or {}) and can_read_member(record, field, key)):
                return read_member(root / record["path"], field, key, members.setdefault(ref, {}))
            value = resolve_input(ref)

            if field is not None:
                value = getattr(value, field)

            if key is not None:
                value = value[key]

            return value

        if record is None:
            return loaded[ref]

        path = record["path"]

        if path is not None and definition:
            types = definition.get("type", [])

            if isinstance(types, str):
                types = [types]

            if "path" in types and (
                record["type"] == "path"
                or record["type"] not in types
            ):
                return str(root / path)

        if ref in loaded:
            return loaded[ref]

        if preloaded is not None and ref in preloaded:
            loaded[ref] = preloaded[ref]
            return loaded[ref]

        content = record.get("content")

        if is_reference(content):
            return resolve_input(**content, definition=definition)

        if path is None:
            loaded[ref] = content
            return content

        props = record.get("properties", {})
        options = {k: props[k] for k in ("csv_schema", "csv_axes") if k in props}
        loaded[ref] = read_data(root / path, record["format"], record["type"], **options)

        return loaded[ref]

    return resolve_input


def map_references(value, transform):
    """保持列表及字典结构，只替换引用。"""
    if is_reference(value):
        return transform(value)
    if isinstance(value, list):
        return [map_references(item, transform) for item in value]
    if isinstance(value, dict):
        return {key: map_references(item, transform) for key, item in value.items()}
    return value


def resolve_parameters(operation, tool, resolve_input):
    """将操作参数中的引用替换为原生函数需要的实际值。"""
    def resolve(name, value):
        definition = tool["parameters"].get(name)
        return map_references(value, lambda ref: resolve_input(**ref, definition=definition))

    return {
        name: resolve(name, value)
        for name, value in operation["parameters"].items()
    }
