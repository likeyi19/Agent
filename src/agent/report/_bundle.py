"""Atomic publication of checked report and visualization directories."""
import os
from pathlib import Path
import shutil
import tempfile

from agent.tools._file_identity import unchanged


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_bundle(staging, destination, checked, *, overwrite, error, code) -> None:
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Bundle already exists: {destination}. "
            "Use overwrite=True to replace it."
        )
    backup: Path | None = None
    staged_installed = False
    parent = destination.parent
    try:
        if destination.exists():
            backup = Path(
                tempfile.mkdtemp(
                    dir=parent,
                    prefix=f".{destination.name}.",
                    suffix=".backup",
                )
            )
            backup.rmdir()
            os.replace(destination, backup)
        try:
            os.replace(staging, destination)
            staged_installed = True
            # Directory rename must deliver the exact files checked in staging.
            unchanged({str(destination / Path(name).relative_to(staging)): stamp
                       for name, stamp in checked.items()})
            _fsync_directory(parent)
        except Exception as publication_error:
            try:
                if backup is not None:
                    if destination.exists():
                        shutil.rmtree(destination)
                    os.replace(backup, destination)
                    backup = None
                    _fsync_directory(parent)
                elif staged_installed and destination.exists():
                    shutil.rmtree(destination)
                    _fsync_directory(parent)
            except Exception as rollback_error:
                raise error(
                    f"{code}_ROLLBACK_FAILED",
                    "Bundle publication failed and rollback requires manual recovery.",
                ) from rollback_error
            raise publication_error
        if backup is not None:
            shutil.rmtree(backup)
            backup = None
            _fsync_directory(parent)
    except FileExistsError:
        raise
    except error:
        raise
    except Exception as exc:
        raise error(
            f"{code}_PUBLISH_FAILED",
            "Bundle could not be published safely.",
        ) from exc
