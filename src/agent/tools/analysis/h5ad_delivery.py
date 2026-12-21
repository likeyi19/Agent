"""Shared bounded HDF5 download I/O; no scientific algorithm or authority."""

from contextlib import contextmanager
import h5py


DESTINATION_OVERHEAD_BYTES = 65_536


class H5ADExportLimitError(ValueError):
    """The completed derivative exceeded its admitted delivery budget."""


@contextmanager
def export_destination(stream, max_bytes):
    """Check the derivative size before it can be inspected or delivered."""
    # A size exception from the file object's write callback can crash HDF5
    # while it unwinds a variable-length write. Check after HDF5 has closed.
    with h5py.File(stream, 'w') as handle:
        yield handle
    stream.flush()
    stream.seek(0, 2)
    size = stream.tell()
    stream.seek(0)
    if size > max_bytes:
        stream.truncate()
        raise H5ADExportLimitError('Prepared H5AD exceeds its admitted byte limit.')
