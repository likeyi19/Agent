"""Finite deployment policy for the existing scientific snapshot owner."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class DeliveryPolicy:
    source_bytes: int | None = None
    delivered_bytes: int | None = None
    logical_bytes: int = 2 * 1024**3
    temporary_bytes: int = 16 * 1024**3
    chunk_bytes: int = 16 * 1024**2
    transfers: int = 2
    checkpoint_bytes: int | None = None

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for key, value in vars(self).items()
               if value is not None or key not in ('source_bytes', 'delivered_bytes', 'checkpoint_bytes')):
            raise ValueError('Scientific delivery limits must be finite positive integers.')
        if self.chunk_bytes > self.logical_bytes:
            raise ValueError('Invalid scientific delivery chunk policy.')

    @classmethod
    def configured(cls):
        return cls(**{name: int(os.environ['AGENT_DELIVERY_' + name.upper()])
                      for name in cls.__dataclass_fields__ if 'AGENT_DELIVERY_' + name.upper() in os.environ})


_POLICY = ContextVar('scientific_delivery_policy', default=None)


def current():
    return _POLICY.get() or DeliveryPolicy.configured()


@contextmanager
def scope(policy):
    from agent.tools.analysis.peak_h5ad import inspection_limits
    token = _POLICY.set(policy)
    try:
        with inspection_limits(policy.logical_bytes, policy.chunk_bytes):
            yield
    finally:
        _POLICY.reset(token)
