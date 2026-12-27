"""科研任务输出路径安排、成果保存及登记。"""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from snapatac2 import PyDNAMotif

from science.formats.writers import file_info, write_data
from storage.database import new_id
from storage.objects import create_object, update_object


def prepare_output_paths(tool, parameters, directory, output_dir):
    """安排原生函数的输出位置，返回需要记录的相对路径。"""
    paths = {}

    def output_path(value, output, index=None):
        if not isinstance(value, (str, Path)) or not value:
            return value

        name = Path(value).name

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

        return str(output_dir / name)

    def relative(path):
        if isinstance(path, str) and path:
            return Path(path).relative_to(directory).as_posix()

        return path

    for name, output in tool["outputs"].items():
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

    if "out_dir" in tool["parameters"]:
        parameters["out_dir"] = str(output_dir)
        paths["out_dir"] = relative(str(output_dir))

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
    if value is None or isinstance(value, (Path, PyDNAMotif)):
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


def _save_loaded(output_dir, loaded, operation_tools, objects, resources):
    """保存任务内存中的实际科研对象。"""
    saved = set()
    written = {}

    for ref, value in loaded.items():
        if value is None:
            continue

        if ref in objects:
            record = objects[ref]

            if record["format"] == "meme":
                continue

            name = record["name"]

        elif ref in resources:
            record = resources[ref]

            if record["format"] == "meme":
                continue

            name = Path(record["path"]).stem

        else:
            tool = operation_tools[ref]
            definitions = tool["outputs"]

            if definitions and all(
                output["type"] == "file"
                for output in definitions.values()
            ):
                continue

            name = tool["name"]

        directory = output_dir / ref
        prepared = False

        for keys, data in _output_items(value):
            if not isinstance(
                data,
                (str, int, float, bool, np.generic),
            ):
                identity = id(data)

                if identity in saved:
                    continue

                saved.add(identity)

            filename = getattr(data, "filename", None)

            if isinstance(filename, (str, Path)):
                if Path(filename).resolve().is_relative_to(output_dir):
                    continue

            if not prepared:
                directory.mkdir(parents=True, exist_ok=True)
                prepared = True

            path, data_type, format = write_data(
                data,
                directory / new_id(),
            )

            written[path] = {
                "name": ".".join(
                    [name, *(str(key) for key in keys)]
                ),
                "type": data_type,
                "format": format,
                "properties": {
                    "source": [ref, *keys],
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
):
    """保存内存对象，统一登记本次执行产生的科研文件。"""
    operation_tools = {
        operation["id"]: tools[operation["tool_id"]]
        for operation in operations
    }

    written = _save_loaded(
        output_dir,
        loaded,
        operation_tools,
        objects,
        resources,
    )

    previous = {
        tuple(record["properties"]["source"]): record
        for record in previous_outputs
        if record["task_id"] == task_id
        and "source" in record["properties"]
    }

    records = []
    replaced = set()

    for path in output_dir.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue

        output = written.get(path)

        if output is None:
            relative = path.relative_to(output_dir)
            ref = relative.parts[0]
            filename = Path(*relative.parts[1:])

            tool = operation_tools.get(ref)

            is_html_figure = (
                path.suffix.lower() == ".html"
                and tool is not None
                and "figure" in tool["outputs"]
            )

            _, data_type, format = file_info(
                path,
                "figure" if is_html_figure else None,
            )

            output = {
                "name": filename.name.removesuffix(
                    f".{format}"
                ),
                "type": data_type,
                "format": format,
                "properties": {
                    "source": [ref, "file", filename.as_posix()],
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

    return records, replaced