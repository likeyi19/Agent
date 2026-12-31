"""科研任务输出路径安排、成果保存及登记。"""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from science.formats.portable import instance, native_files, saved_plot

from science.formats.writers import file_info, write_data
from storage.database import new_id
from storage.objects import create_object, update_object
from science.formats.properties import get_properties

from .inputs import input_ids, is_reference


def automatic_parameters(tool):
    """由 runtime 直接提供的参数。"""
    return {"out_dir"} if "out_dir" in tool["parameters"] else set()


def planned_parameters(tool, parameters, outputs=()):
    """复制计划时去掉执行目录，保留输出文件名及格式。"""
    def filename(value):
        if isinstance(value, list):
            return [filename(item) for item in value]
        return Path(value).name if isinstance(value, str) else value

    result = parameters.copy()
    for name in automatic_parameters(tool):
        result.pop(name, None)
    for output in (*tool["outputs"].get("file", {}).values(), *outputs):
        name = output.get("path_parameter") or output.get("parameter")
        if name in result:
            result[name] = filename(result[name])
    return result


def prepare_output_paths(tool, parameters, directory, output_dir, outputs=()):
    """安排原生函数的输出位置，返回需要记录的相对路径。"""
    paths = {}

    def output_path(value, output, index=None):
        if not isinstance(value, (str, Path)) or not value:
            return value

        name = Path(value).name
        if name in ("", ".", ".."):
            raise ValueError("请提供输出文件名")

        if output.get("format"):
            suffix = "." + output["format"]

            if not name.endswith(suffix):
                name += suffix

        elif not Path(name).suffix:
            if output["type"] == "figure":
                name += ".png"

            elif output["type"] == "AnnData":
                name += ".h5ad"

        if index is not None:
            prefix = f"{index}_"

            if not name.startswith(prefix):
                name = prefix + name

        path = output_dir / name
        if output.get("directory"):
            path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def relative(path):
        if isinstance(path, str) and path:
            return Path(path).relative_to(directory).as_posix()

        return path

    files = dict(tool["outputs"].get("file", {}))
    known = {f.get("path_parameter") for f in files.values()}
    for item in outputs:
        key = item["parameter"]
        if key not in known:
            files[("explicit", key)] = {"path_parameter": key, "type": "file",
                                         "directory": item["directory"]}
    for name, output in files.items():
        parameter = output.get("path_parameter")

        if not parameter or parameter not in parameters:
            continue

        value = parameters[parameter]

        if value is True:
            types = tool["parameters"][parameter].get("type", [])

            if "boolean" in types and "path" in types:
                value = name

        if isinstance(value, (list, tuple)):
            values = [
                output_path(item, output, index)
                for index, item in enumerate(value)
            ]

            parameters[parameter] = values
            paths[parameter] = [relative(item) for item in values]

        elif isinstance(value, (str, Path)) and value:
            path = output_path(value, output)

            parameters[parameter] = path
            paths[parameter] = relative(path)

    for name in automatic_parameters(tool):
        parameters[name] = str(output_dir)
        paths[name] = relative(str(output_dir))

    if paths:
        output_dir.mkdir(parents=True, exist_ok=True)

    return paths


def _is_plain_data(value):
    """判断是否为可以整体保存的普通数据。"""
    if isinstance(value, dict):
        return all(_is_plain_data(item) for item in value.values())

    if isinstance(value, (list, tuple)):
        return all(_is_plain_data(item) for item in value)

    return value is None or isinstance(
        value,
        (str, int, float, bool, np.generic),
    )


def _output_items(value, keys=()):
    """逐个取得需要独立保存的科研对象。"""
    if value is None or isinstance(value, Path) or instance(value, "snapatac2", "PyDNAMotif"):
        return

    if isinstance(value, Axes):
        value = value.figure

    if isinstance(value, (dict, list, tuple)):
        if not _is_plain_data(value):
            items = (
                value.items()
                if isinstance(value, dict)
                else enumerate(value)
            )

            for key, item in items:
                yield from _output_items(item, (*keys, key))

            return

    yield keys, value


def inplace_refs(op, tool, objects, result, *, potential=False):
    """找出按本次调用约定可能被原地更新的输入。"""
    params = op["parameters"]
    rules = tool["outputs"].get("inplace", {})
    # 读入宿主和失败清理使用所有可能被修改的输入。成功保存尊重显式选择。
    if "save_inputs" in op:
        explicit = dict.fromkeys(op["save_inputs"], {})
        rules = rules | explicit if potential else explicit
    for name, rule in rules.items():
        when = rule.get("when", {})
        if not potential and rule.get("result_key") and not (result or {}).get(rule["result_key"]):
            continue
        if "return" in when and result is not None:
            continue
        if any(
            params.get(k, tool["parameters"].get(k, {}).get("default")) != v
            for k, v in when.items() if k != "return"
        ):
            continue
        for ref in input_ids(params.get(name)):
            while is_reference(parent := objects.get(ref, {}).get("content")):
                ref = parent["ref"]
            yield ref


def _output_sources(directory, operations, operation_tools, objects, loaded):
    """内存来源 UUID → 最后产生或更新它的操作 UUID。"""
    sources = {}
    for op in operations:
        oid = op["id"]
        tool = operation_tools[oid]
        params = op["parameters"]
        outputs = tool["outputs"]
        result = loaded.get(oid)
        if op.get("save", True) and result is not None and outputs.keys() != {"file"}:
            # 原生函数已经写出同一返回值时，直接登记文件。
            if not any(
                file.get("same_as_return")
                and (path := params.get(file["path_parameter"]))
                and (directory / path).is_file()
                for file in outputs.get("file", {}).values()
            ):
                sources[oid] = oid

        for ref in inplace_refs(op, tool, objects, result):
            sources[ref] = oid
    return sources


def track_output_files(stack, result, operation_dir):
    """本批新建的文件由本批关闭。借用的输入和普通内存对象不归此处管理。"""
    seen = set()
    for _, data in _output_items(result):
        filename = getattr(data, "filename", None)
        if not isinstance(filename, (str, Path)) or id(data) in seen:
            continue
        if not Path(filename).resolve().is_relative_to(operation_dir):
            continue
        close = getattr(data, "close", None)
        if close is None and getattr(data, "isbacked", False):
            close = getattr(data.file, "close", None)
        if callable(close):
            stack.callback(close)
            seen.add(id(data))


def _save_loaded(output_dir, loaded, operation_tools, sources, skip_ids, errors, ignored):
    """只保存实际返回值和声明过原地更新的输入。"""
    written = {}

    for ref, producer in sources.items():
        value = loaded.get(ref)
        tool = operation_tools[producer]
        name = tool["name"]

        directory = output_dir / ref
        prepared = False

        for keys, data in _output_items(value):
            if not isinstance(
                data,
                (str, int, float, bool, np.generic),
            ):
                identity = id(data)

                if identity in skip_ids:
                    continue

                skip_ids.add(identity)

            filename = getattr(data, "filename", None)

            if isinstance(filename, (str, Path)):
                if Path(filename).resolve().is_relative_to(output_dir):
                    continue

            if not prepared:
                directory.mkdir(parents=True, exist_ok=True)
                prepared = True

            # 单一返回值可在清单中给出文件名；组合返回值仍各自保存。
            filename = None
            if not keys and ref == producer:
                filename = (tool["outputs"].get("return") or {}).get("filename")
            base = directory / (Path(filename).name if filename else new_id())
            try:
                properties = get_properties(data, saved=True)
                path, data_type, format = write_data(data, base)
            except (TypeError, ValueError) as error:
                if errors is None:
                    raise
                # 某一项无法表示时保留其他独立成果，不把未写完的文件当作原生输出。
                errors[producer] = f"Output export failed ({type(data).__name__}): {error}"
                ignored.update(f for f in directory.iterdir() if f.stem == base.stem)
                continue

            written[path] = data, {
                "name": path.stem if filename else ".".join([name, *(str(key) for key in keys)]),
                "type": data_type,
                "format": format,
                "properties": {
                    "source": [ref, *keys],
                    **({"modified_by": producer} if producer != ref else {}),
                    **properties,
                },
            }

    return written


def save_outputs(
    db,
    directory,
    output_dir,
    conversation_id,
    task_id,
    operations,
    tools,
    objects,
    resources,
    loaded,
    previous_outputs=(),
    *,
    output_cache=None,
    unsafe_refs=(),
    output_files=None,
    export_errors=None,
):
    """保存内存对象，统一登记本次执行产生的科研文件。"""
    operation_tools = {
        operation["id"]: tools[operation["tool_id"]]
        for operation in operations
    }

    sources = _output_sources(directory, operations, operation_tools, objects, loaded)
    # 同一对象可能还以其他引用出现，backed 对象还可能直接写在输出目录里。
    skip_ids = set()
    for op in operations:
        oid = op["id"]
        if oid not in sources:
            continue
        tool = operation_tools[oid]
        params = op["parameters"]
        save = params.get("save") if tool["name"].startswith("scanpy.pl.") else None
        for spec in tool["outputs"].get("file", {}).values():
            if spec.get("type") == "figure" and (path := params.get(spec.get("path_parameter"))):
                save = Path(path).name if isinstance(path, str) else path
                break
        if save:
            plot = saved_plot(loaded.get(oid), output_dir / oid, save, formats=("png", "svg"))
            if plot:
                skip_ids.add(id(plot[0]))
    unsafe_paths = set()
    for ref in unsafe_refs:
        sources.pop(ref, None)
        for _, data in _output_items(loaded.get(ref)):
            skip_ids.add(id(data))
            filename = getattr(data, "filename", None)
            if isinstance(filename, (str, Path)):
                unsafe_paths.add(Path(filename).resolve())
    written = _save_loaded(output_dir, loaded, operation_tools, sources, skip_ids, export_errors, unsafe_paths)

    previous = {
        tuple(record["properties"]["source"]): record
        for record in previous_outputs
        if record["task_id"] == task_id
        and "source" in record["properties"]
    }

    records = []
    replaced = set()
    native = {}
    for oid, tool in operation_tools.items():
        if tool["name"] == "web.native.call":
            native.update(native_files(output_dir / oid))

    for path in output_dir.rglob("*") if output_files is None else output_files:
        if path.is_symlink() or not path.is_file():
            continue

        data, output = written.get(path, (None, None))

        if output is None:
            relative = path.relative_to(output_dir)
            ref = relative.parts[0]
            filename = Path(*relative.parts[1:])

            # 训练收尾与请求可能交错。只排除该操作的控制文件，保留普通空文件。
            if filename.parts == ("finish.request",) and (path.parent / "completed/training_summary.json").is_file():
                continue

            # 长任务可将已独立完成的文件放入 completed，保留中断前的产物。
            finished = filename.parts[0] == "completed"
            if path in unsafe_paths or (finished and path.suffix == ".part"):
                continue
            if ref not in operation_tools and not finished:
                continue
            tool = operation_tools.get(ref, {"outputs": {}})
            if filename.as_posix() in tool["outputs"].get("transient", ()):
                continue
            is_html_figure = (
                path.suffix.lower() == ".html"
                and "figure" in tool["outputs"].get("file", {})
            )

            kind, properties = native.get(path, (None, {}))
            _, data_type, format = file_info(path, "figure" if is_html_figure else kind)

            output = {
                "name": filename.name.removesuffix(
                    f".{format}"
                ),
                "type": data_type,
                "format": format,
                "properties": {
                    **properties, "source": [ref, "file", filename.as_posix()],
                },
            }

        output["path"] = path.relative_to(directory)

        source = tuple(output["properties"]["source"])
        existing = previous.get(source)

        if existing:
            record = update_object(
                db,
                conversation_id,
                existing["id"],
                replace_properties=True,
                **output,
            )

            if existing.get("path"):
                replaced.add(existing["path"])

        else:
            record = create_object(
                db,
                conversation_id,
                task_id=task_id,
                **output,
            )

        records.append(record)
        if output_cache is not None and data is not None:
            output_cache[record["id"]] = data

    return records, replaced
