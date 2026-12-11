"""Compatibility entry point for the bundled file-only hand-eye example."""

from opencv_dataflow.example_plugins.hand_eye_review import (
    Capture,
    Evidence,
    Refine,
    Review,
    Samples,
    canonical,
    load_sample,
    refine_mount,
    register,
)

__all__ = [
    "Capture", "Evidence", "Refine", "Review", "Samples", "canonical", "load_sample",
    "refine_mount", "register",
]
