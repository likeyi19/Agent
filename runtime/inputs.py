"""科研操作的输入记录准备及参数解析。"""

from science.formats.readers import read_data
from storage.catalog import load_resources
from storage.objects import load_objects


def is_reference(value):
    """判断是否为科研输入引用。"""
    return (
        isinstance(value, dict)
        and isinstance(value.get("ref"), str)
        and value.keys() <= {"ref", "field", "key", "parameter"}
    )


def input_ids(value):
    """取得参数中引用的 UUID。"""
    if is_reference(value):
        yield value["ref"]

    elif isinstance(value, list):
        for item in value:
            yield from input_ids(item)

    elif isinstance(value, dict):
        for item in value.values():
            yield from input_ids(item)


def prepare_inputs(db, conversation_id, operations, objects, resources):
    """复用已有清单记录，批量补充缺失的对象和资源信息。"""
    pending = set()
    visited = set()

    for operation in operations:
        visited.add(operation["id"])

        for value in operation["parameters"].values():
            pending.update(input_ids(value))

    pending -= visited
    missing_resources = []

    while pending:
        visited.update(pending)

        missing_objects = [
            ref for ref in pending
            if ref not in resources
            and objects.get(ref, {}).get("path") is None
            and "content" not in objects.get(ref, {})
        ]

        if missing_objects:
            objects.update(
                load_objects(db, conversation_id, missing_objects)
            )

        parents = set()

        for ref in pending:
            if ref in objects:
                content = objects[ref].get("content")

                if is_reference(content):
                    parents.add(content["ref"])

            elif "path" not in resources.get(ref, {}):
                missing_resources.append(ref)

        pending = parents - visited

    if missing_resources:
        resources.update(load_resources(db, missing_resources))


def make_input_resolver(
    data_root,
    directory,
    objects,
    resources,
    loaded,
    operations,
    preloaded=None,
):
    """为当前任务创建共用的科研输入解析函数。"""
    resources_dir = data_root / "resources"

    def resolve_input(
        ref,
        definition=None,
        *,
        field=None,
        key=None,
        parameter=None,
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

        if field is not None or key is not None:
            value = resolve_input(ref)

            if field is not None:
                value = getattr(value, field)

            if key is not None:
                value = value[key]

            return value

        if ref in objects:
            record = objects[ref]
            root = directory

        elif ref in resources:
            record = resources[ref]
            root = resources_dir

        else:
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

        loaded[ref] = read_data(
            root / path,
            record["format"],
            record["type"],
        )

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
