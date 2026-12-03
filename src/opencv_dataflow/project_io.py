"""Publish complete project files from unique temporary files in the same directory."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_project_text(path, text):
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=".dataflow-", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
