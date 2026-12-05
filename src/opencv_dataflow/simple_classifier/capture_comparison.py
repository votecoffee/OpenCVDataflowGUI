"""Compare immutable classifications retained in one Results review session."""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .completed_review import CompletedClassificationCapture


@dataclass(frozen=True)
class _Entry:
    capture: CompletedClassificationCapture
    report: dict


class CaptureComparison:
    def __init__(self, *, max_captures=16, max_bytes=96 * 1024 * 1024):
        self._entries = []
        self.reference = 0
        self._max_captures = max_captures
        self._max_bytes = max_bytes
        self.evicted = 0

    def __len__(self):
        return len(self._entries)

    def capture(self, index):
        return self._entries[index].capture

    def add(self, capture):
        for index, entry in enumerate(self._entries):
            if entry.capture.record.identifier == capture.record.identifier:
                return index
        self._entries.append(_Entry(capture, capture.report()))
        while len(self) > 1 and (
            len(self) > self._max_captures or self._retained_bytes() > self._max_bytes
        ):
            self._entries.pop(0)
            self.reference = max(0, self.reference - 1)
            self.evicted += 1
        return len(self) - 1

    def _retained_bytes(self):
        assets = {}
        arrays = 0
        for entry in self._entries:
            capture = entry.capture
            arrays += capture.source_pixels.nbytes + capture.image.nbytes
            assets.update((id(content), len(content)) for _, content in capture.record.assets)
        return arrays + sum(assets.values())

    def _comparison_guard(self, report, reference):
        assets, reference_assets = report["asset_sha256"], reference["asset_sha256"]
        if not assets or not reference_assets:
            return "Executed recipe unavailable"
        if assets != reference_assets:
            return "Executed recipe changed"
        labels = {row["label"] for row in report["prediction"]["probabilities"]}
        reference_labels = {row["label"] for row in reference["prediction"]["probabilities"]}
        if labels != reference_labels:
            return "Candidate labels changed"
        return None

    def comparison(self, index):
        report = self._entries[index].report
        ref = self._entries[self.reference].report
        prediction, baseline = report["prediction"], ref["prediction"]
        current = {row["label"]: row["score"] for row in prediction["probabilities"]}
        previous = {row["label"]: row["score"] for row in baseline["probabilities"]}
        if index == self.reference:
            status = "Reference"
        else:
            status = self._comparison_guard(report, ref) or (
                "Winner changed" if prediction["label"] != baseline["label"] else "Same winner"
            )
        comparable = status in {"Winner changed", "Same winner"}
        return {
            "status": status,
            "winner_changed": prediction["label"] != baseline["label"] if comparable else None,
            "candidate_changes_pp": (
                {label: score - previous[label] for label, score in current.items()}
                if comparable
                else {}
            ),
            "gap_change_pp": (
                report["winning_gap_percentage_points"] - ref["winning_gap_percentage_points"]
                if comparable
                else None
            ),
            "confusion_change_pp": (
                prediction["confusion"] - baseline["confusion"] if comparable else None
            ),
        }

    def score_limits(self, minimum_score, maximum_confusion):
        """Preview inclusive limits on captures comparable to the reference."""
        if not 0 <= minimum_score <= 100 or not 0 <= maximum_confusion <= 100:
            raise ValueError("Both score limits must be between 0% and 100%")
        if not self._entries:
            raise ValueError("Capture a completed classification before previewing limits")
        reference = self._entries[self.reference].report
        rows = []
        for entry in self._entries:
            report = entry.report
            prediction = report["prediction"]
            score, confusion = prediction["score"], prediction["confusion"]
            unavailable = self._comparison_guard(report, reference)
            reasons = []
            if unavailable:
                reasons.append(unavailable)
                meets = None
            else:
                if score < minimum_score:
                    reasons.append("Winner score below minimum")
                if confusion > maximum_confusion:
                    reasons.append("Confusion above maximum")
                meets = not reasons
            rows.append({
                "execution_binding": entry.capture.record.identifier,
                "execution_count": report["provenance"]["execution_count"],
                "source_sha256": report["source_image"]["sha256"],
                "asset_sha256": dict(report["asset_sha256"]),
                "winner": prediction["label"],
                "score": score,
                "confusion": confusion,
                "meets_limits": meets,
                "reasons": reasons,
            })
        return {
            "model": "simple_classify_score_limits_preview_v1",
            "reference_execution_binding": self.capture(self.reference).record.identifier,
            "profile": reference["profile"],
            "minimum_winner_score_pct": minimum_score,
            "maximum_confusion_pct": maximum_confusion,
            "evicted_capture_count": self.evicted,
            "captures": rows,
        }

    def export_score_limits(self, path, minimum_score, maximum_confusion):
        return self._write_json(path, self.score_limits(minimum_score, maximum_confusion))

    def report(self, index):
        return deepcopy(self._entries[index].report)

    def export(self, path):
        if not self._entries:
            raise ValueError("Capture a completed classification before exporting")
        document = {
            "model": "simple_classify_capture_comparison_v1",
            "reference_execution_binding": self.capture(self.reference).record.identifier,
            "evicted_capture_count": self.evicted,
            "captures": [
                {**entry.report, "comparison": self.comparison(index)}
                for index, entry in enumerate(self._entries)
            ],
        }
        return self._write_json(path, document)

    @staticmethod
    def _write_json(path, document):
        payload = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        target = Path(path)
        with target.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        return target
