"""Replay attributed ARMBench and VisA examples and render their spatial evidence."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from render_practical_results import (
    AMBER,
    BACKGROUND,
    CYAN,
    EXAMPLES,
    GREEN,
    MUTED,
    load_json,
    panel,
    rgb,
    run_ticket,
    text,
)

from opencv_dataflow.assistant_api import ProjectSession

COVERAGE_BG = (49, 89, 117)
OUTSIDE = (26, 42, 61)
UNKNOWN = (230, 173, 81)
FOREGROUND = (115, 230, 171)
FALSE_FLAG = (235, 86, 150)
MISSED = (66, 220, 251)
OVERLAP = (107, 241, 144)


def monochrome(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def paste_center(image, artwork, left, top, size, resample=Image.Resampling.BICUBIC):
    thumb = ImageOps.contain(image, size, resample)
    offset = ((size[0] - thumb.width) // 2, (size[1] - thumb.height) // 2)
    artwork.paste(thumb, (left + offset[0], top + offset[1]))


def tote_replay():
    root = EXAMPLES / "pixel_segmentation"
    case = root / "armbench_tote"
    unknown_case = root / "dev/completed_runtime/unobserved"
    planned = monochrome(case / "region.png") > 0
    assert np.array_equal(planned, monochrome(unknown_case / "region.png") > 0)
    fields = {
        "mask": "foreground",
        "inspected": "observed",
        "score_map": "votes",
    }
    rows = []
    for project in (case, unknown_case):
        with ProjectSession.open(project / "project.json") as session:
            source = session.graph.blocks["source"]
            for path in source.parameters["paths"]:
                states = run_ticket(session)
                result = session.graph.blocks["segment"].last_result
                raster = {name: np.asarray(result.outputs[key]).copy()
                          for key, name in fields.items()}
                foreground = raster["foreground"] != 0
                observed = raster["observed"] != 0
                assert foreground.shape == observed.shape == planned.shape
                assert not np.any(foreground & ~observed)
                assert not np.any(observed & ~planned)
                assert np.isfinite(raster["votes"][observed]).all()
                rows.append({
                    "image": rgb(source.last_result.outputs["image"]),
                    "frame": Path(path).name,
                    "measured": states["segment"],
                    "foreground": foreground,
                    "observed": observed,
                    "votes": raster["votes"],
                })
    assert [(row["measured"], int(row["observed"].sum()), int(row["foreground"].sum()))
            for row in rows] == [(True, 183848, 97845), (True, 183848, 0), (False, 0, 0)]
    label_path = load_json(case / "validation.json")[0]["labels"]
    labels = monochrome(case / label_path)
    expected = (labels == 2) & rows[0]["observed"]
    actual = rows[0]["foreground"] & (labels != 0)
    iou = int((expected & actual).sum()) / int((expected | actual).sum())
    assert round(iou * 100, 1) == 94.8
    return planned, rows, iou


def tote_artwork(output):
    planned, rows, iou = tote_replay()
    artwork = Image.new("RGB", (1130, 848), BACKGROUND)
    draw = ImageDraw.Draw(artwork)
    text(draw, (22, 12), "Segment inventory in a tote", 35)
    text(draw, (23, 62), "Held-out photos and a controlled loss of observations", 21, MUTED)
    for x, heading in ((29, "Photo and cavity"), (387, "Evaluated pixels and mask"),
                       (747, "Raw forest votes")):
        text(draw, (x, 105), heading, 22)

    captions = ("Loaded tote", "Observed empty tote", "Loaded tote · validity removed")
    details = ("Inventory in the cavity", "Zero foreground with complete coverage",
               "Unavailable after the validity control")
    coordinates, _ = cv2.findContours(
        planned.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    receipts = []
    for index, (row, label, detail) in enumerate(zip(rows, captions, details)):
        top = 138 + index * 213
        panel(draw, 22, top, 1085, 202)
        camera = np.asarray(row["image"]).copy()
        cv2.drawContours(camera, coordinates, -1, (101, 217, 237), 3, cv2.LINE_AA)
        observed, foreground = row["observed"], row["foreground"]
        unavailable = planned & ~observed
        categorical = np.full((*planned.shape, 3), OUTSIDE, dtype=np.uint8)
        categorical[observed] = COVERAGE_BG
        categorical[unavailable] = UNKNOWN
        categorical[foreground] = FOREGROUND
        votes = np.uint8(np.clip(np.where(observed, row["votes"], 0), 0, 1) * 255)
        heat = cv2.cvtColor(cv2.applyColorMap(votes, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        heat[~planned] = OUTSIDE
        heat[unavailable] = UNKNOWN
        paste_center(Image.fromarray(camera), artwork, 33, top + 5, (328, 153))
        for left, image in ((389, categorical), (745, heat)):
            paste_center(
                Image.fromarray(image), artwork, left, top + 5, (328, 153),
                Image.Resampling.NEAREST,
            )
        observed_count, foreground_count = int(observed.sum()), int(foreground.sum())
        text(draw, (37, top + 160), label, 18)
        text(
            draw, (392, top + 160),
            f"{observed_count:,} inspected · {foreground_count:,} foreground",
            17,
        )
        text(draw, (748, top + 160), detail, 17, MUTED)
        receipts.append({
            "case": label, "frame": row["frame"], "evaluated": row["measured"],
            "inspected_pixels": observed_count, "foreground_pixels": foreground_count,
        })

    text(
        draw, (23, 781),
        "Mask colors: green inventory · blue evaluated background · "
        "amber unavailable · dark outside cavity",
        15, MUTED,
    )
    ramp = cv2.cvtColor(
        cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(1, 256), cv2.COLORMAP_VIRIDIS),
        cv2.COLOR_BGR2RGB,
    )
    artwork.paste(Image.fromarray(ramp).resize((143, 11)), (879, 786))
    text(draw, (849, 779), "0", 15)
    text(draw, (1032, 779), "1 vote", 15)
    text(draw, (23, 813), "Source: Amazon.com, Inc. · ARMBench Sparrow · CC BY 4.0", 16, MUTED)
    artwork.save(output, optimize=True)
    return {"loaded_iou": iou, "cases": receipts}


def reference_replay(case):
    old = load_json(case / "evaluation.json")
    data = []
    with ProjectSession.open(case / "project.json") as session:
        paths = session.graph.blocks["source"].parameters["paths"]
        assert [entry["image"] for entry in old] == paths
        for truth_record in old:
            states = run_ticket(session)
            assert states["matcher"] and not states["inspection"]
            result = session.graph.blocks["inspection"].last_result.outputs
            report = result["inspection"]
            assert report["evaluated"] and report["coverage"] >= 0.98
            assert "defect_area_above_maximum" in report["failures"]
            observed = result["inspected_mask"] > 0
            predicted = result["defect_mask"] > 0
            if "ground_truth_mask" in truth_record:
                expected = monochrome(case / truth_record["ground_truth_mask"]) > 0
            else:
                expected = np.zeros_like(predicted)
            assert predicted.shape == observed.shape == expected.shape
            truth_pixels, overlap = int(expected.sum()), int((predicted & expected).sum())
            covered_truth = int((expected & observed).sum())
            metrics = {
                "source": Path(truth_record["image"]).name,
                "label": truth_record["label"],
                "decision": "reject",
                "coverage": report["coverage"],
                "flagged_reference_pixels": int(result["defect_area"]),
                "flagged_source_pixels": int(predicted.sum()),
                "truth_pixels": truth_pixels,
                "covered_truth_pixels": covered_truth,
                "overlap_pixels": overlap,
            }
            if truth_pixels:
                expected_metrics = truth_record["mask_metrics"]
                assert (overlap, covered_truth, int(predicted.sum())) == (
                    expected_metrics["true_positive_pixels"],
                    expected_metrics["covered_truth_pixels"],
                    expected_metrics["predicted_pixels"],
                )
            data.append((metrics, rgb(session.graph.blocks["source"].last_result.outputs["image"]),
                         observed, predicted, expected))
    return data


def reference_panel(row):
    _, photo, observed, predicted, truth = row
    frame = np.asarray(photo).copy()
    outline, _ = cv2.findContours(
        observed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(frame, outline, -1, (101, 217, 237), 2, cv2.LINE_AA)
    composite = np.uint8(np.asarray(photo, dtype=np.float32) * 0.58)
    composite[predicted & ~truth] = FALSE_FLAG
    composite[truth & ~predicted] = MISSED
    composite[predicted & truth] = OVERLAP
    return Image.fromarray(frame), Image.fromarray(composite)


def reference_artwork(output):
    rows = reference_replay(EXAMPLES / "reference_inspect/visa_pcb2")
    by_source = {row[0]["source"]: row for row in rows}
    chosen = tuple(
        by_source[name] for name in (
            "test-normal-0011.jpg", "test-anomaly-002.jpg", "test-anomaly-003.jpg",
        )
    )
    normal = sum(row[0]["label"] == "normal" for row in rows)
    anomalous = sum(row[0]["label"] == "anomaly" for row in rows)
    artwork = Image.new("RGB", (1120, 904), BACKGROUND)
    draw = ImageDraw.Draw(artwork)
    text(draw, (23, 10), "Reference inspection on held-out PCBs", 34)
    text(
        draw, (24, 58),
        f"Area gate rejected {normal}/{normal} normal boards and "
        f"{anomalous}/{anomalous} anomalous boards.",
        21, MUTED,
    )
    for x, heading in ((35, "Decision and defect overlap"), (384, "Photo and inspected area"),
                       (741, "Flagged pixels vs. annotation")):
        text(draw, (x, 104), heading, 21)
    for index, row in enumerate(chosen):
        top = 139 + index * 235
        metrics = row[0]
        panel(draw, 22, top, 1076, 221)
        image, composite = reference_panel(row)
        paste_center(image, artwork, 374, top + 5, (340, 211))
        paste_center(composite, artwork, 732, top + 5, (340, 211))
        title = ("False alarm on normal PCB", "Partial defect overlap", "Missed annotated defect")
        text(draw, (36, top + 12), title[index], 22)
        text(draw, (36, top + 44), metrics["source"], 17, MUTED)
        text(draw, (36, top + 80), "Area gate: reject", 19, AMBER)
        text(draw, (36, top + 111),
             f"{metrics['flagged_reference_pixels']:,} flagged reference px", 18)
        if metrics["truth_pixels"]:
            text(
                draw, (36, top + 149),
                f"{metrics['overlap_pixels']:,} / {metrics['truth_pixels']:,} truth px overlap",
                18, GREEN if metrics["overlap_pixels"] else CYAN,
            )
            text(draw, (36, top + 181), f"{metrics['covered_truth_pixels']:,} truth px inspected",
                 16, MUTED)
        else:
            text(draw, (36, top + 149), "Publisher label: normal", 18, MUTED)

    text(draw, (23, 854), "Magenta · flag outside truth", 15, "#ff9ac1")
    text(draw, (326, 854), "Cyan · annotated pixel missed", 15, CYAN)
    text(draw, (656, 854), "Green · pixel overlap", 15, GREEN)
    text(draw, (23, 877), "Source: VisA PCB2 · Zou, Jeong, Pemula, Zhang and Dabeer · CC BY 4.0",
         15, MUTED)
    artwork.save(output, optimize=True)
    return [row[0] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New folder for the rendered previews")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cv2.setNumThreads(2)
    report = {
        "tote": tote_artwork(args.output / "tote-coverage-replay.png"),
        "reference": reference_artwork(args.output / "pcb-reference-replay.png"),
    }
    (args.output / "spatial-results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
