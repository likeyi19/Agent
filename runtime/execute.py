"""科研任务及操作执行。"""

from asyncio import CancelledError
from contextlib import ExitStack
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import math
import sys
from threading import Lock

import numpy as np

from science import progress
from science.visualization import configure_fonts, figure_scope, panel_palette, space_legends
from storage.catalog import load_tools
from storage.conversations import conversation_dir
from storage.database import connect, new_id, now
from storage.objects import unused_paths
from storage.operations import update_operation
from storage.tasks import update_task

from .inputs import (
    make_input_resolver,
    prepare_inputs,
    resolve_parameters,
    references,
)
from .invoke import invoke
from .output import inplace_refs, prepare_output_paths, save_outputs, track_output_files


_scanpy_plot_lock = Lock()


@cache
def package_version(package):
    """只查询实际载入的包，进程内复用，不枚举环境。"""
    module = sys.modules.get(package)
    if not module:
        return None
    if package in sys.stdlib_module_names:
        return sys.version.split()[0]
    installed = vars(module).get("__version__")
    if isinstance(installed, str):
        return installed
    try:
        return version(package)
    except (PackageNotFoundError, ValueError, OSError):
        return None


def execution_info(tool, parameters):
    """只保存签名里已知且未传入的简单默认值，不保存运行时数据。"""
    defaults = {k: spec["default"] for k, spec in tool.get("parameters", {}).items()
                if k not in parameters and "default" in spec
                and isinstance(spec["default"], (str, int, float, bool, type(None)))}
    facts = {"defaults": defaults} if defaults else {}
    package = tool["name"].partition(".")[0]
    installed = package_version(package)
    if installed:
        facts["software"] = {"name": "Python" if package in sys.stdlib_module_names else package,
                             "version": installed}
    return facts


def _invoke(tool, parameters, output_dir):
    """Scanpy 的 save 是文件名后缀，目录由进程共享的 figdir 指定。"""
    if not tool["name"].startswith("scanpy.pl."):
        return invoke(tool, parameters)

    from scanpy import settings

    if tool["name"] in ("scanpy.pl.embedding", "scanpy.pl.umap") and parameters.get("palette") is None:
        palette = panel_palette(parameters["adata"], parameters.get("color"))
        if palette:
            parameters = dict(parameters, palette=palette)

    with _scanpy_plot_lock:
        if isinstance(parameters.get("save"), str):
            parameters["save"] = Path(parameters["save"]).name
        previous = settings.figdir
        try:
            settings.figdir = output_dir
            result = invoke(tool, parameters)
            if parameters.get("return_fig") and parameters.get("wspace") is None:
                space_legends(result)
            return result
        finally:
            settings.figdir = previous


def whole_inputs(operations, tools, objects):
    """同批需要完整对象或原地写入时，成员引用与宿主共享内存。"""
    whole = set()
    for op in operations:
        for ref in references(op["parameters"]):
            if ref.get("field") is None:
                whole.add(ref["ref"])
        whole.update(inplace_refs(op, tools[op["tool_id"]], objects, None, potential=True))
    return whole


def execute_task(
    data_root,
    conversation,
    task_id,
    operations,
    tools,
    objects,
    resources,
    loaded,
    *,
    previous_outputs=(),
    preloaded=None,
    finalize=True,
):
    """按计划执行。成功后 preloaded 只保留按成果 UUID 索引的本批内存结果。"""
    configure_fonts()
    conversation_id = conversation["id"]
    directory = conversation_dir(data_root, conversation).resolve()

    task_dir = directory / "outputs" / task_id
    output_dir = task_dir / new_id()

    running_id = None
    completed = {}
    failure = None
    canceled = False
    unsafe_refs = ()

    with connect(data_root) as db, ExitStack() as files:
        try:
            missing_tools = {
                operation["tool_id"]
                for operation in operations
                if "parameters" not in tools.get(operation["tool_id"], {})
            }

            if missing_tools:
                tools.update(load_tools(db, list(missing_tools)))

            prepare_inputs(
                db,
                conversation_id,
                operations,
                objects,
                resources,
            )

            resolve_input = make_input_resolver(
                data_root,
                directory,
                objects,
                resources,
                loaded,
                completed,
                preloaded,
                whole=whole_inputs(operations, tools, objects),
            )

            if not update_task(db, conversation_id, task_id, "running"):
                raise LookupError(f"Task not found: {task_id}")

            for operation in operations:
                operation_id = operation["id"]

                updated = update_operation(
                    db,
                    task_id,
                    operation_id,
                    status="running",
                    started_at=now(),
                    completed_at=None,
                    error=None,
                )

                if not updated:
                    raise LookupError(
                        f"Operation not found: {operation_id}"
                    )

                db.commit()

                running_id = operation_id

                tool = tools[operation["tool_id"]]

                invoking = False
                paths = {}
                try:
                    parameters = resolve_parameters(operation, tool, resolve_input, loaded)
                    operation_dir = output_dir / operation_id
                    paths = prepare_output_paths(tool, parameters, directory, operation_dir,
                                                 operation.get("outputs", ()))
                    # 长时间调用开始前即可通过操作记录找到输出目录。
                    if "out_dir" in paths:
                        operation["parameters"].update(paths)
                        update_operation(db, task_id, operation_id, parameters=operation["parameters"])
                        db.commit()
                    invoking = True
                    with progress.operation(operation_id), figure_scope():
                        loaded[operation_id] = _invoke(tool, parameters, operation_dir)
                    if paths:
                        track_output_files(files, loaded[operation_id], operation_dir)
                except (CancelledError, Exception) as error:
                    failure = error
                    canceled = isinstance(error, CancelledError)
                    if invoking:
                        unsafe_refs = set(inplace_refs(operation, tool, objects, None, potential=True))
                    # 仅把无托管写入或原地修改的参数错误交回本轮规划。取消、导出和系统错误保持终态。
                    if (not finalize and isinstance(error, (ValueError, TypeError, LookupError, AttributeError))
                            and not unsafe_refs and not paths and not operation.get("outputs")
                            and not tool["outputs"].get("file") and "out_dir" not in tool["parameters"]):
                        operation["can_replan"] = True
                    changes = {
                        "status": "canceled" if canceled else "failed", "completed_at": now(),
                        "error": None if canceled else f"{type(error).__name__}: {error}",
                    }
                else:
                    changes = {"status": "completed", "completed_at": now(), "error": None}
                    if paths:
                        operation["parameters"].update(paths)
                        changes["parameters"] = operation["parameters"]

                if invoking:
                    facts = execution_info(tool, parameters)
                    if not operation.get("save", True) and operation_id in loaded:
                        value = loaded[operation_id]
                        if isinstance(value, np.generic):
                            value = value.item()
                        if isinstance(value, (str, bool, int)) or isinstance(value, float) and math.isfinite(value):
                            operation["result"] = facts["result"] = value
                    if facts:
                        changes["execution"] = facts
                update_operation(db, task_id, operation_id, **changes)
                operation.update(changes)
                running_id = None
                if failure is not None:
                    break
                completed[operation_id] = operation

            db.commit()

            output_cache, export_errors = {}, {}
            with db:
                outputs, replaced = save_outputs(
                    db,
                    directory,
                    output_dir,
                    conversation_id,
                    task_id,
                    completed.values(),
                    tools,
                    objects,
                    resources,
                    loaded,
                    previous_outputs,
                    output_cache=output_cache,
                    unsafe_refs=unsafe_refs,
                    export_errors=export_errors,
                )
                for oid, message in export_errors.items():
                    completed[oid].update(status="failed", error=message)
                    update_operation(db, task_id, oid, status="failed", error=message)
                    if failure is None:
                        failure = ValueError(message)

                status = "completed" if finalize else "pending"
                if failure is not None:
                    status = "canceled" if canceled else "failed"
                update_task(db, conversation_id, task_id, status)

        except Exception as error:
            if running_id is not None:
                update_operation(
                    db,
                    task_id,
                    running_id,
                    status="failed",
                    completed_at=now(),
                    error=f"{type(error).__name__}: {error}",
                )

            update_task(db, conversation_id, task_id, "failed")
            db.commit()

            raise

        if preloaded is not None:
            preloaded.clear()
            preloaded.update(output_cache)

        for path in unused_paths(db, conversation_id, replaced):
            old_file = (directory / path).resolve()

            if old_file.is_relative_to(task_dir):
                old_file.unlink(missing_ok=True)

        # 取消时也先登记已完成的成果，再退出本次请求，避免进入后续规划。
        if failure is not None and (finalize or canceled):
            raise failure
        return outputs
