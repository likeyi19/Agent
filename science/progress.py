"""仅将实际消费完毕的批次进度发给当前操作的观察者。"""
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

observer = ContextVar("progress_observer", default=None)
_current = ContextVar("active_operation", default=None)


@contextmanager
def operation(operation_id):
    token = _current.set(operation_id)
    try:
        yield
    finally:
        _current.reset(token)


def batches(items, total=None):
    send, key = observer.get(), _current.get()
    if not send or not key:
        return items

    count = len(items) if total is None else total

    def tracked():
        last = 0
        for i, item in enumerate(items, 1):
            yield item
            now = monotonic()
            if observer.get() and (i == 1 or i == count or now - last >= 0.4):
                try:
                    send(("progress", (key, i / count)))
                except OSError:
                    # Web 重启时计算仍可继续。
                    observer.set(None)
                last = now

    return tracked()
