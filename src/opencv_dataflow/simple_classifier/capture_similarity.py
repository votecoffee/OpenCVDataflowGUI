"""Bounded visual suggestions for images on opposite sides of a planned split."""

from collections import defaultdict
from dataclasses import dataclass
from heapq import nsmallest

import cv2
import numpy as np

MAX_DISTANCE = 6
MAX_COMPARISONS = 250_000
MAX_PAIRS = 128
_ALL_BITS = (1 << 64) - 1
_BAND_WIDTHS = (10, 9, 9, 9, 9, 9, 9)


@dataclass(frozen=True, order=True)
class CapturePair:
    distance: int
    training: tuple[int, int]
    validation: tuple[int, int]


@dataclass(frozen=True)
class CaptureSuggestions:
    pairs: tuple[CapturePair, ...] = ()
    found: int = 0
    comparisons: int = 0
    partial: bool = False
    skipped_uniform: int = 0


def difference_hash(pixels):
    """64-bit horizontal difference hash of a 9 by 8 grayscale thumbnail."""
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(reduced[:, 1:] > reduced[:, :-1]).tobytes(), "big")


def _bands(signature):
    for index, width in enumerate(_BAND_WIDTHS):
        yield index, signature & ((1 << width) - 1)
        signature >>= width


def related_captures(samples, signatures, assignments, *, check):
    """Return the closest same-class candidates across training and validation."""
    examples = tuple(assignments.values())
    training, validation = [], []
    skipped = 0
    for sample in samples:
        key = sample.class_index, sample.image_index
        if key not in signatures:
            continue
        if signatures[key] in (0, _ALL_BITS):
            skipped += 1
            continue
        (validation if sample.validation else training).append((key, sample))
    index = defaultdict(list)
    for key, _ in validation:
        check()
        for band in _bands(signatures[key]):
            index[key[0], band].append(key)
    validation_rows = dict(validation)
    comparisons = found = 0
    partial = False

    def candidates():
        nonlocal comparisons, found, partial
        for key, sample in training:
            check()
            signature = signatures[key]
            # Six changed bits cannot hit all seven disjoint bands.
            possible = {other for band in _bands(signature)
                        for other in index.get((key[0], band), ())}
            first = examples[key[0]][key[1]]
            for other in sorted(possible):
                if comparisons == MAX_COMPARISONS:
                    partial = True
                    return
                comparisons += 1
                if comparisons % 128 == 0:
                    check()
                if sample.fingerprint == validation_rows[other].fingerprint:
                    continue  # Exact copies have their own dataset issue.
                second = examples[other[0]][other[1]]
                if ((first.specimen_id and first.specimen_id == second.specimen_id)
                        or (first.recording_id and first.recording_id == second.recording_id)):
                    continue  # The existing split check already reports the shared ID.
                distance = (signature ^ signatures[other]).bit_count()
                if distance <= MAX_DISTANCE:
                    found += 1
                    yield CapturePair(distance, key, other)

    pairs = tuple(nsmallest(MAX_PAIRS, candidates()))
    return CaptureSuggestions(pairs, found, comparisons, partial, skipped)
