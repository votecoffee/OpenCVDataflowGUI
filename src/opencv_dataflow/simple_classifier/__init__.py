"""Trainable OpenCV whole-image classifier."""

from .model import (
    Classifier,
    Example,
    TrainingDescriptorCache,
    TrainingHealth,
    load_classifier,
    train_classifier,
)

__version__ = "0.3.14"

__all__ = [
    "Classifier", "Example", "TrainingDescriptorCache", "TrainingHealth",
    "load_classifier", "train_classifier",
]
