"""The browser chooses a catalog entry or submits a message. Neither path has a Web planner."""
from asyncio import CancelledError
from contextlib import contextmanager
import fcntl
import os
import signal
import traceback

from storage import catalog, conversations, operations, tasks
from storage.database import connect


def exclusive(folder):
    return conversation_lock(folder)


@contextmanager
def conversation_lock(folder, *, shared=False):
    """After a server restart a surviving worker still owns the conversation."""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        yield
    finally:
        os.close(descriptor)


def native(root, chat, body):
    from runtime.execute import execute_task
    from runtime.output import planned_parameters

    resources, inputs = {}, {}
    with connect(root) as db:
        if "native" in body:
            from .native import prepare
            request = body["native"]
            key, params, inputs, resources = prepare(db, chat["id"], request)
            tools = catalog.load_tools(db, key)
            title = request["package"] + "." + request["function"]
        else:
            key = body["tool_id"]
            tools = catalog.load_tools(db, key)
            title = tools[key]["name"]
            if title == "web.native.call":
                raise ValueError("Select a native function")
            params = planned_parameters(tools[key], body["parameters"])
        task = tasks.create_task(db, chat["id"], summary=title)
        op = operations.create_operation(db, task["id"], key, params)
    execute_task(root, chat, task["id"], [op], tools, inputs, resources, {})


def run(root, chat, body, model, channel, api_key=None):
    os.setsid()

    def interrupt(*_):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise CancelledError()

    signal.signal(signal.SIGTERM, interrupt)
    from science.progress import observer
    observer.set(channel.send)
    channel.send(("ready", None))
    try:
        with exclusive(conversations.conversation_dir(root, chat)):
            if "tool_id" in body or "native" in body:
                native(root, chat, body)
                return
            from openai import OpenAI
            from agent import handle_message

            provider = model.pop("_provider", None)
            base_url = provider or "https://api.openai.com/v1"
            with OpenAI(base_url=base_url, api_key=api_key) as connection:
                if provider:
                    from llm.providers import ChatProvider
                    client = ChatProvider(connection)
                else:
                    client = connection
                handle_message(client, model, root, chat["user_id"], chat["id"],
                               body.get("content", ""), body.get("attachments"),
                               task_id=body.get("task_id"), answers=body.get("answers"),
                               message_id=body.get("message_id"), query=body.get("query"),
                               resume_from=body.get("resume_from"))
    except CancelledError:
        pass
    except Exception as error:
        traceback.print_exc()
        if isinstance(error, OSError) and error.errno:
            channel.send(("diagnostic", {"errno": error.errno, "reason": os.strerror(error.errno)}))
        channel.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        channel.close()
