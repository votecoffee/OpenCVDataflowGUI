"""Pair recorded training predictions by assigned label and decoded image."""

from collections import Counter
from dataclasses import dataclass
from enum import IntEnum


class Outcome(IntEnum):
    NEW_MISTAKE = 0
    CORRECTED = 1
    STILL_WRONG = 2
    STILL_CORRECT = 3

    @property
    def label(self):
        return ("New mistake", "Corrected", "Still wrong", "Still correct")[self]


@dataclass(frozen=True)
class HeldOutSample:
    label: str
    filename: str
    prediction: str
    score: float
    confusion: float
    assignment: tuple[int, int]

    @property
    def correct(self):
        return self.label == self.prediction


@dataclass(frozen=True)
class HeldOutSnapshot:
    profile: str
    samples: dict[tuple[str, str], HeldOutSample]

    @classmethod
    def from_training(cls, assignments, health):
        labels = tuple(assignments)
        samples = {}
        for row, digest in zip(health.predictions, health.validation_fingerprints, strict=True):
            label = labels[row.class_index]
            samples[label, digest] = HeldOutSample(
                label, assignments[label][row.image_index].path.name, labels[row.predicted_index],
                row.score, row.confusion, (row.class_index, row.image_index),
            )
        return cls(health.profile, samples)


@dataclass(frozen=True)
class HeldOutChange:
    before: HeldOutSample
    after: HeldOutSample

    @property
    def outcome(self):
        if self.before.correct:
            return Outcome.STILL_CORRECT if self.after.correct else Outcome.NEW_MISTAKE
        return Outcome.CORRECTED if self.after.correct else Outcome.STILL_WRONG


@dataclass(frozen=True)
class HeldOutComparison:
    rows: tuple[HeldOutChange, ...]
    baseline_only: int
    current_only: int

    @property
    def counts(self):
        return Counter(row.outcome for row in self.rows)


def compare_holdouts(baseline, current):
    common = baseline.samples.keys() & current.samples.keys()
    rows = [HeldOutChange(baseline.samples[key], current.samples[key]) for key in common]
    rows.sort(key=lambda row: (row.outcome, row.after.assignment))
    return HeldOutComparison(
        tuple(rows), len(baseline.samples) - len(rows), len(current.samples) - len(rows),
    )
