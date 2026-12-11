"""Replay the public PCB and steel examples and render their result galleries."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from opencv_dataflow.assistant_api import ProjectSession

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "examples" / "Simple Plugins"
FONT = ROOT / "src/opencv_dataflow/fonts/NotoSans-Regular.ttf"

BACKGROUND = "#102035"
CARD = "#192c43"
INK = "#f1f6fc"
MUTED = "#bcc8d9"
CYAN = "#65d9ed"
GREEN = "#a2e8b6"
AMBER = "#ffd987"
YELLOW = "#fff386"

PCB_CASES = (
    ("Teaching board", "Present and on location"),
    ("Separate board photo", "Present and on location"),
    ("Shifted U2 control", "Present, outside placement window"),
    ("Removed U2 control", "U2 not found"),
)
STEEL_CASES = (
    "images/test/inclusion/05.jpg",
    "images/test/linear_scratch/01.jpg",
    "images/test/pit/01.jpg",
)
PROFILES = (("surface_texture", "Surface texture"), ("color_and_layout", "Color and layout"))


def text(draw, xy, message, size=20, color=INK):
    draw.text(xy, message, fill=color, font=ImageFont.truetype(str(FONT), size))


def rgb(pixels):
    return Image.fromarray(cv2.cvtColor(np.asarray(pixels), cv2.COLOR_BGR2RGB))


def panel(draw, left, top, width, height):
    draw.rounded_rectangle(
        (left, top, left + width, top + height), radius=11, fill=CARD, outline="#314861", width=1,
    )


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_ticket(session):
    run, = session.run()["runs"]
    assert all(block["state"] in {"pass", "fail"} for block in run["blocks"]), run
    return {block["id"]: block["state"] == "pass" for block in run["blocks"]}


def pcb_replay(case):
    nominal = load_json(case / "sources.json")["u2_nominal_point_in_crop"]
    outputs = []
    with ProjectSession.open(case / "project.json") as session:
        for _ in PCB_CASES:
            states = run_ticket(session)
            assert states["datum"] and states["u2_window"]
            matched = session.graph.blocks["u2_presence"].last_result.outputs
            pose = matched["pose"]
            center = tuple(row[2] for row in pose["source_to_target"][:2]) if pose else None
            result = {
                "presence": states["u2_presence"],
                "placement": states["u2_position"],
                "pose_xy": center,
                "offset_px": math.dist(center, nominal) if center is not None else None,
                "overlay": rgb(matched["overlay"]),
            }
            if not outputs:
                camera = session.graph.blocks["board_image"].last_result.outputs["image"]
                crop = session.graph.blocks["u2_window"].last_result.outputs["geometry"]
                board = rgb(camera)
                ImageDraw.Draw(board).polygon(
                    [tuple(point) for point in crop["source_corners"]], outline=CYAN, width=4,
                )
            outputs.append(result)
    assert [(item["presence"], item["placement"]) for item in outputs] == [
        (True, True), (True, True), (True, False), (False, False),
    ]
    return board, nominal, outputs


def draw_u2(case, output):
    board, nominal, results = pcb_replay(case)
    artwork = Image.new("RGB", (1060, 710), BACKGROUND)
    draw = ImageDraw.Draw(artwork)
    text(draw, (24, 13), "Inspect U2 placement on the PCB", 33)
    text(
        draw, (25, 63), "Register the board, then inspect the same crop on every frame.",
        20, MUTED,
    )

    panel(draw, 24, 104, 372, 566)
    text(draw, (40, 120), "Registration and crop", 25)
    text(draw, (40, 160), "Cyan box · area searched for U2", 18, CYAN)
    artwork.paste(ImageOps.contain(board, (338, 300)), (41, 195))
    text(draw, (41, 470), "Inspection decisions", 21)
    text(draw, (41, 508), "Presence · U2 found in the crop", 17)
    text(draw, (41, 537), "Placement · found at nominal position", 17)
    text(draw, (41, 578), "Cyan cross · nominal origin", 16, CYAN)
    text(draw, (41, 601), "Yellow ring · detected pose origin", 16, YELLOW)
    text(draw, (41, 624), "Green edges · match    Red · missing", 16, MUTED)

    thumb_width = 230
    for index, ((name, decision), item) in enumerate(zip(PCB_CASES, results), 1):
        left = 413 + ((index - 1) % 2) * 313
        top = 104 + ((index - 1) // 2) * 286
        panel(draw, left, top, 298, 273)
        text(draw, (left + 13, top + 7), name, 21)
        image = ImageOps.contain(item["overlay"], (thumb_width, 198))
        scale = image.width / item["overlay"].width
        x = left + (298 - image.width) // 2
        y = top + 37
        artwork.paste(image, (x, y))
        nx, ny = (x + nominal[0] * scale, y + nominal[1] * scale)
        draw.line((nx - 7, ny, nx + 7, ny), fill=CYAN, width=2)
        draw.line((nx, ny - 7, nx, ny + 7), fill=CYAN, width=2)
        if item["pose_xy"] is not None:
            px, py = (x + item["pose_xy"][0] * scale, y + item["pose_xy"][1] * scale)
            if item["offset_px"] > 2.0:
                draw.line((nx, ny, px, py), fill=YELLOW, width=2)
            draw.ellipse((px - 9, py - 9, px + 9, py + 9), outline=YELLOW, width=2)
        text(draw, (left + 13, top + 233), decision, 16, GREEN if item["placement"] else AMBER)
        if item["offset_px"] is not None:
            detail = f"{item['offset_px']:.1f} px from nominal in the aligned crop"
        else:
            detail = "No accepted component pose"
        text(draw, (left + 13, top + 253), detail, 14, MUTED)

    text(
        draw, (24, 681),
        "Source: VisA PCB2 · Zou, Jeong, Pemula, Zhang and Dabeer · CC BY 4.0",
        15, MUTED,
    )
    artwork.save(output, optimize=True)
    return [{key: value for key, value in item.items() if key != "overlay"} for item in results]


def steel_replay(case):
    reference = load_json(case / "evaluation.json")
    truth = {row["path"]: row for row in load_json(case / "ground_truth.json")}
    by_profile = {}
    pictures = {}
    for key, _ in PROFILES:
        rows = by_profile[key] = {}
        with ProjectSession.open(case / f"{key}.json") as session:
            source = session.graph.blocks["steel_crops"]
            for path in source.parameters["paths"]:
                run_ticket(session)
                output = session.graph.blocks["classifier"].last_result.outputs
                entry = rows[path] = {
                    "expected": truth[path]["label"],
                    "label": output["label"],
                    "score": output["score"],
                    "confusion": output["confusion"],
                    "runner_up": output["probabilities"][1],
                }
                assert len(output["probabilities"]) == 7
                assert math.isclose(
                    sum(score["score"] for score in output["probabilities"]), 100.0, abs_tol=1e-6,
                )
                assert math.isclose(
                    entry["confusion"], 100 * entry["runner_up"]["score"] / entry["score"],
                    abs_tol=1e-6,
                )
                if key == PROFILES[0][0] and path in STEEL_CASES:
                    pictures[path] = rgb(source.last_result.outputs["image"])
        expected = reference[key]["test"]
        assert len(expected) == len(rows) == 42
        for frozen in expected:
            actual = rows[frozen["path"]]
            assert (actual["expected"], actual["label"]) == (frozen["expected"], frozen["label"])
            for field in ("score", "confusion"):
                assert math.isclose(actual[field], frozen[field], abs_tol=0.005)
    return by_profile, pictures, truth


def steel_sample_artwork(profiles, pictures, truth, output):
    artwork = Image.new("RGB", (1060, 707), BACKGROUND)
    draw = ImageDraw.Draw(artwork)
    text(draw, (22, 10), "Route cold-rolled steel defects", 33)
    totals = [sum(row["label"] == row["expected"] for row in profiles[key].values())
              for key, _ in PROFILES]
    text(
        draw, (23, 57),
        f"Held-out test images · {totals[0]}/42 texture · {totals[1]}/42 color and layout",
        20, MUTED,
    )
    text(draw, (34, 101), "Labeled sample", 22)
    for x, (_, title) in zip((348, 699), PROFILES):
        text(draw, (x, 101), title, 22)
    for row_index, path in enumerate(STEEL_CASES):
        top = 137 + row_index * 178
        truth_row = truth[path]
        panel(draw, 22, top, 300, 164)
        text(draw, (34, top + 6), f"Expected: {truth_row['label']}", 18)
        crop = ImageOps.contain(pictures[path], (270, 124))
        crop_draw = ImageDraw.Draw(crop)
        for _, cx, cy, width, height in truth_row["yolo_annotations"]:
            crop_draw.rectangle((
                max(0, (cx - width / 2) * crop.width),
                max(0, (cy - height / 2) * crop.height),
                min(crop.width - 1, (cx + width / 2) * crop.width),
                min(crop.height - 1, (cy + height / 2) * crop.height),
            ), outline=CYAN, width=2)
        artwork.paste(crop, (22 + (300 - crop.width) // 2, top + 33))
        for left, (key, _) in zip((335, 686), PROFILES):
            data = profiles[key][path]
            correct = data["label"] == truth_row["label"]
            panel(draw, left, top, 338, 164)
            text(draw, (left + 13, top + 8), "Correct" if correct else "Misclassified",
                 20, GREEN if correct else AMBER)
            text(draw, (left + 13, top + 43), f"{data['label']} · {data['score']:.1f}%", 19)
            runner = data["runner_up"]
            text(
                draw, (left + 13, top + 76),
                f"Runner-up: {runner['label']} · {runner['score']:.1f}%", 15, MUTED,
            )
            text(draw, (left + 13, top + 114), f"Confusion {data['confusion']:.1f}%", 18)
    text(
        draw, (22, 675),
        "Cyan boxes: publisher annotations · CR7-DET v1, "
        "Shengquan Jiang and Xiaoyu Wang · CC BY 4.0",
        15, MUTED,
    )
    artwork.save(output, optimize=True)


def steel_counts(profiles, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    labels = (
        "Inclusion", "Dent", "Oil spot", "Pit", "Punching",
        "Linear scratch", "Macular discoloration",
    )
    tick_labels = (*labels[:-2], "Scratch", "Macular")
    figure = Figure(figsize=(9.6, 4.9), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    heatmap = None
    for axis, (key, title) in zip(axes, PROFILES):
        count = Counter((row["expected"], row["label"]) for row in profiles[key].values())
        matrix = np.array([[count[actual, predicted] for predicted in labels] for actual in labels])
        assert np.all(matrix.sum(axis=1) == 6)
        heatmap = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=6)
        axis.set_title(f"{title} · {matrix.trace()}/42 correct")
        axis.set_xticks(range(7), tick_labels, rotation=43, ha="right")
        axis.set_yticks(range(7), tick_labels)
        axis.set_xlabel("Predicted label")
        axis.tick_params(length=0)
        for row in range(7):
            for column in range(7):
                value = matrix[row, column]
                axis.text(column, row, str(value), ha="center", va="center",
                          color="white" if value >= 4 else "#142034")
    axes[0].set_ylabel("Publisher label")
    figure.colorbar(heatmap, ax=axes, shrink=0.65, label="Test images")
    figure.suptitle("CR7-DET held-out decisions · six images per publisher label")
    figure.savefig(output, dpi=135)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="New folder for the rendered previews and receipt",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cv2.setNumThreads(2)
    pcb = draw_u2(
        EXAMPLES / "pattern_matching/pcb_component_inspection",
        args.output / "u2-placement.png",
    )
    steel, pictures, truth = steel_replay(EXAMPLES / "image_classification/steel_defect_routing")
    steel_sample_artwork(steel, pictures, truth, args.output / "steel-case-reviews.png")
    steel_counts(steel, args.output / "steel-class-counts.png")
    receipt = {"pcb": pcb, "steel": {
        key: {"correct": sum(row["label"] == row["expected"] for row in rows.values()),
              "tested": len(rows)}
        for key, rows in steel.items()
    }}
    (args.output / "results.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
