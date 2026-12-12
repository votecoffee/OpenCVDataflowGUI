"""Score the VisA holdout and audit the recipe threshold on setup normals."""

import json
import sys

import cv2
import numpy as np
from build_example import ASSETS, HERE, prepared_name

from opencv_dataflow.assistant_api import ProjectSession


def read_mask(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE) > 0


def result_masks(tool):
    child = tool.graph.blocks["coverage"]
    return (
        tool.last_result.outputs["defect_mask"] != 0,
        child.last_result.outputs["mask"] != 0,
    )


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def audit_setup(project, setup):
    with ProjectSession.open(project) as session:
        loader = session.graph.blocks["replay"]
        loader.parameters["paths"] = [f"assets/{prepared_name(row)}" for row in setup]
        tool = session.graph.blocks["surface"]
        contrast, supported = [], []
        for _ in setup:
            session.run()
            assert tool.last_result.passed and tool.last_result.outputs["surface_count"] == 4
            contrast.append(tool.graph.blocks["contrast"].last_result.outputs["image"])
            supported.append(result_masks(tool)[1])
        area = tool.parameters["defect_min_area"]
        saved_threshold = int(tool.parameters["dark_contrast_threshold"])
        kernel_size = tool.graph.blocks["clean"].parameters["kernel"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    def all_clear(threshold):
        for values, support in zip(contrast, supported, strict=True):
            selection = ((values > threshold) & support).astype(np.uint8)
            opened = cv2.morphologyEx(selection, cv2.MORPH_OPEN, kernel)
            _, _, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            if np.any(stats[1:, cv2.CC_STAT_AREA] >= area):
                return False
        return True

    limit = next(threshold for threshold in range(256) if all_clear(threshold))
    return {
        "setup_images": [prepared_name(row) for row in setup],
        "smallest_clear_contrast_threshold": limit,
        "saved_contrast_threshold": saved_threshold,
        "margin": saved_threshold - limit,
        "minimum_flagged_area_px": area,
    }


def evaluate(project, test):
    rows = []
    with ProjectSession.open(project) as session:
        tool = session.graph.blocks["surface"]
        for row in test:
            session.run()
            result = tool.last_result
            if result is None:
                raise ValueError(tool.error)
            predicted, support = result_masks(tool)
            name = prepared_name(row)
            truth = read_mask(ASSETS / f"truth-{name}") if row["mask"] else np.zeros_like(support)
            actual = session.graph.blocks["final"].last_result.outputs["judgment"]["passed"]
            true_count = int(truth.sum())
            predicted_count = int(predicted.sum())
            overlap = int((predicted & truth).sum())
            rows.append(
                {
                    "image": name,
                    "label": row["label"],
                    "expected_pass": row["label"] == "normal",
                    "actual_pass": actual,
                    "surface_count": result.outputs["surface_count"],
                    "flagged_components": result.outputs["report"]["count"],
                    "flagged_pixels": predicted_count,
                    "labeled_pixels": true_count,
                    "labeled_pixels_inside_support": int((truth & support).sum()),
                    "overlap_pixels": overlap,
                    "mask_precision": ratio(overlap, predicted_count),
                    "mask_recall": ratio(overlap, true_count),
                    "mask_iou": ratio(overlap, predicted_count + true_count - overlap),
                }
            )
    return rows


def main():
    project = HERE / "surface_defect_inspection.json"
    rows = json.loads((HERE / "source_manifest.json").read_bytes())["selection"]
    setup = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if any(row["label"] != "normal" for row in setup):
        raise ValueError("Only publisher setup-normal images may calibrate the threshold")
    reference = audit_setup(project, setup)
    tests = evaluate(project, test)
    return {
        "opencv": cv2.__version__,
        "setup": reference,
        "scored": len(tests),
        "verdicts_matched": sum(row["expected_pass"] == row["actual_pass"] for row in tests),
        "normal_false_alarms": sum(r["expected_pass"] and not r["actual_pass"] for r in tests),
        "anomalies_with_mask_overlap": sum(r["overlap_pixels"] > 0 for r in tests),
        "holdout": tests,
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(main(), indent=2) + "\n")
