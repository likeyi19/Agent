"""科研操作的输入记录准备及参数解析。"""

from dataclasses import dataclass, field
from pathlib import Path

from science.formats.h5ad import can_read_member, read_member
from science.formats.portable import as_pandas
from science.formats.readers import read_data
from science.formats.tables import TABLE_ATTRIBUTES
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
    """同批共用一个解析器，递归解析成员时不让闭包持有整批对象。"""
    return _Resolver(directory, data_root / "resources", objects, resources, loaded,
                     operations, preloaded, whole)


@dataclass
class _Resolver:
    directory: Path
    resources_dir: Path
    objects: dict
    resources: dict
    loaded: dict
    operations: dict
    preloaded: dict | None
    whole: set | None
    members: dict = field(default_factory=dict)

    def __call__(
        self,
        ref,
        definition=None,
        *,
        field=None,
        key=None,
        parameter=None,
        as_path=False,
    ):
        """取得实际科研对象、文件路径或内部成员。"""
        if field == "$id":
            if ref not in self.objects or key is not None or parameter is not None or as_path:
                raise ValueError("$id 只能引用已登记的完整对象编号")
            return ref
        if parameter is not None:
            value = self.operations[ref]["parameters"][parameter]

            if key is not None:
                value = value[key]

            if isinstance(value, list):
                return [
                    str(self.directory / item)
                    if isinstance(item, str)
                    else item
                    for item in value
                ]

            if isinstance(value, str):
                return str(self.directory / value)

            return value

        record = self.objects.get(ref) or self.resources.get(ref)
        root = self.directory if ref in self.objects else self.resources_dir

        if as_path:
            if not record or not record.get("path") or field is not None or key is not None:
                raise ValueError("文件路径需要已有文件对象或资源")
            return str(root / record["path"])

        if field and "." in field:
            # 先走原有成员读取路径，连续属性不影响带点的实际键名。
            first, *rest = field.split(".")
            value = self(ref, field=first)
            for attr in rest:
                value = getattr(value, attr)
            return value if key is None else value[key]

        if field is not None or key is not None:
            if (self.whole is not None and ref not in self.whole and ref not in self.loaded
                    and ref not in (self.preloaded or {}) and can_read_member(record, field, key)):
                return read_member(root / record["path"], field, key, self.members.setdefault(ref, {}))
            value = self(ref)

            if field is not None:
                value = getattr(value, field)

            if key is not None:
                value = value[key]

            return value

        if record is None:
            return self.loaded[ref]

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

        if ref in self.loaded:
            return self.loaded[ref]

        if self.preloaded is not None and ref in self.preloaded:
            self.loaded[ref] = self.preloaded[ref]
            return self.loaded[ref]

        content = record.get("content")

        if is_reference(content):
            return self(**content, definition=definition)

        if path is None:
            self.loaded[ref] = content
            return content

        props = record.get("properties", {})
        options = {k: props[k] for k in ("csv_schema", "csv_axes") if k in props}
        value = read_data(root / path, record["format"], record["type"], **options)
        if record["format"] == "csv" and record["type"] == "table":
            value.attrs.update({k: props[k] for k in TABLE_ATTRIBUTES if k in props})
        self.loaded[ref] = value
        return value


def map_references(value, transform):
    """保持列表及字典结构，只替换引用。"""
    if is_reference(value):
        return transform(value)
    if isinstance(value, list):
        return [map_references(item, transform) for item in value]
    if isinstance(value, dict):
        return {key: map_references(item, transform) for key, item in value.items()}
    return value


def resolve_parameters(operation, tool, resolve_input, loaded=None):
    """将操作参数中的引用替换为原生函数需要的实际值。"""
    package = tool.get("name", "").partition(".")[0]

    def resolve(name, value):
        definition = tool["parameters"].get(name)
        # 自研工具声明的表格输入以 pandas 为公共接口。其余原生包保留原类型。
        types = (definition or {}).get("type") or ()
        pandas_input = package == "pandas" or (package == "science" and "table" in types)

        def bind(ref):
            data = resolve_input(**ref, definition=definition)
            if not pandas_input:
                return data
            frame = as_pandas(data)
            # 原地方法的后续引用与保存都必须指向实际修改的对象。
            if (frame is not data and name == "self" and operation["parameters"].get("inplace") is True
                    and loaded is not None and loaded.get(ref["ref"]) is data):
                loaded[ref["ref"]] = frame
            return frame

        return map_references(value, bind)

    return {
        name: resolve(name, value)
        for name, value in operation["parameters"].items()
    }
