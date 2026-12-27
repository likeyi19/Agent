"""科研任务及操作执行。"""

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
from .output import prepare_output_paths, save_outputs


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
):
    """按照已有科研计划连续执行任务中的操作。"""
    conversation_id = conversation["id"]
    directory = conversation_dir(data_root, conversation).resolve()

    task_dir = directory / "outputs" / task_id
    output_dir = task_dir / new_id()

    running_id = None
    completed = {}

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

                parameters = resolve_parameters(
                    operation,
                    tool,
                    resolve_input,
                )

                paths = prepare_output_paths(
                    tool,
                    parameters,
                    directory,
                    output_dir / operation_id,
                )

                loaded[operation_id] = invoke(tool, parameters)

                changes = {
                    "status": "completed",
                    "completed_at": now(),
                }

                if paths:
                    operation["parameters"].update(paths)
                    changes["parameters"] = operation["parameters"]

                update_operation(
                    db,
                    task_id,
                    operation_id,
                    **changes,
                )

                completed[operation_id] = operation
                running_id = None

            db.commit()

            with db:
                outputs, replaced = save_outputs(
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
                    previous_outputs,
                )

                update_task(
                    db,
                    conversation_id,
                    task_id,
                    "completed",
                )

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

        for path in unused_paths(db, conversation_id, replaced):
            old_file = (directory / path).resolve()

            if old_file.is_relative_to(task_dir):
                old_file.unlink(missing_ok=True)

        return outputs