"""Shared bounded HDF5 download I/O; no scientific algorithm or authority."""

from contextlib import contextmanager
import h5py


class H5ADExportLimitError(ValueError):
    """The completed derivative exceeded its admitted delivery budget."""


class _ExportWriter:
    """Never unwind an HDF5 variable-length write through a Python callback."""

    def __init__(self, stream):
        self.stream = stream
        self.error = None

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, data):
        if self.error is None:
            try:
                return self.stream.write(data)
            except (OSError, ValueError) as exc:
                self.error = exc
        # The entire failed derivative is discarded after HDF5 closes.
        return memoryview(data).nbytes

    def truncate(self, size):
        if self.error is None:
            try:
                return self.stream.truncate(size)
            except (OSError, ValueError) as exc:
                self.error = exc


@contextmanager
def export_destination(stream, max_bytes):
    """Check the derivative size before it can be inspected or delivered."""
    writer = _ExportWriter(stream)
    try:
        with h5py.File(writer, 'w') as handle:
            yield handle
    finally:
        if writer.error is not None:
            raise writer.error
    stream.flush()
    stream.seek(0, 2)
    size = stream.tell()
    stream.seek(0)
    if size > max_bytes:
        stream.truncate()
        raise H5ADExportLimitError('Prepared H5AD exceeds its admitted byte limit.')
