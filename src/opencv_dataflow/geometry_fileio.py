"""Exclusive publication of files staged beside their destinations."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

MAX_GEOMETRY_BYTES = 256 * 1024 * 1024


def geometry_output(path, prefix):
    return exclusive_output(
        path, prefix, MAX_GEOMETRY_BYTES, "Geometry files are limited to 256 MiB"
    )


@contextmanager
def exclusive_output(path, prefix, maximum_bytes, limit_message):
    """Publish the complete file atomically and preserve any existing destination."""
    temporary = None
    try:
        with NamedTemporaryFile(prefix=prefix, dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            yield stream
            if stream.tell() > maximum_bytes:
                raise ValueError(limit_message)
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
