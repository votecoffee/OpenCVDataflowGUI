"""Resolve host-owned interpreters for isolated optional vision backends."""

import os
import sys
from pathlib import Path

from .parameter_validation import ValidationError


def isolated_python(env_name, runtime, title):
    configured = os.environ.get(env_name)
    relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    default = Path(sys.prefix).parent / ".local/runtimes" / runtime / relative
    executable = Path(configured) if configured else default
    if (
        not executable.is_absolute()
        or not executable.is_file()
        or executable.parent.resolve() == Path(sys.executable).parent.resolve()
    ):
        raise ValidationError(f"Set {env_name} to the isolated {title} Python executable")
    return executable
