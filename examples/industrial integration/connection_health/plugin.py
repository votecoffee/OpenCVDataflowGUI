"""Compatibility entry point for the bundled offline connection health replay."""

from opencv_dataflow.example_plugins.recorded_connection_health import (
    RecordedHealth,
    RecordedProbe,
    register,
)

__all__ = ["RecordedHealth", "RecordedProbe", "register"]
