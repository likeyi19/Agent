"""科研任务及操作执行。"""

from pathlib import Path
from threading import Lock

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
)
from .invoke import invoke
from .output import inplace_refs, prepare_output_paths, save_outputs


_scanpy_plot_lock = Lock()


def _invoke(tool, parameters, output_dir):
    """Scanpy 的 save 是文件名后缀，目录由进程共享的 figdir 指定。"""
    if not tool["name"].startswith("scanpy.pl."):
        return invoke(tool, parameters)

    from scanpy import settings

    with _scanpy_plot_lock:
        if isinstance(parameters.get("save"), str):
            parameters["save"] = Path(parameters["save"]).name
        previous = settings.figdir
        try:
            settings.figdir = output_dir
            return invoke(tool, parameters)
        finally:
            settings.figdir = previous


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
    conversation_id = conversation["id"]
    directory = conversation_dir(data_root, conversation).resolve()

    task_dir = directory / "outputs" / task_id
    output_dir = task_dir / new_id()

    running_id = None
    completed = {}
    failure = None
    unsafe_refs = ()

    with connect(data_root) as db:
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
                try:
                    parameters = resolve_parameters(operation, tool, resolve_input)
                    operation_dir = output_dir / operation_id
                    paths = prepare_output_paths(tool, parameters, directory, operation_dir)
                    invoking = True
                    loaded[operation_id] = _invoke(tool, parameters, operation_dir)
                except Exception as error:
                    failure = error
                    if invoking:
                        unsafe_refs = set(inplace_refs(operation, tool, objects, None))
                    changes = {
                        "status": "failed", "completed_at": now(),
                        "error": f"{type(error).__name__}: {error}",
                    }
                else:
                    changes = {"status": "completed", "completed_at": now(), "error": None}
                    if paths:
                        operation["parameters"].update(paths)
                        changes["parameters"] = operation["parameters"]

                update_operation(db, task_id, operation_id, **changes)
                operation.update(changes)
                running_id = None
                if failure is not None:
                    break
                completed[operation_id] = operation

            db.commit()

            output_cache = {}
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
                )

                status = "completed" if finalize else "pending"
                update_task(db, conversation_id, task_id, "failed" if failure is not None else status)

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

        # 独立调用保留原异常，Agent 根据操作状态和已登记成果生成回复。
        if failure is not None and finalize:
            raise failure
        return outputs
