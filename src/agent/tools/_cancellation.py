"""Repository-owned cooperative tool checkpoints; no scientific parameters."""
from contextlib import contextmanager
from contextvars import ContextVar

_check = ContextVar('agent_tool_cancellation', default=None)
_files = ContextVar('agent_tool_cancellation_files', default=())


class ToolWorkCancelled(Exception):
    pass


@contextmanager
def cancellation_scope(check, *, files=None):
    token = _check.set(check)
    file_token = None if files is None else _files.set(tuple(files))
    try:
        yield
    finally:
        if file_token is not None:
            _files.reset(file_token)
        _check.reset(token)


def cancellation_checkpoint():
    callback = _check.get()
    if callback is not None and callback():
        raise ToolWorkCancelled()
