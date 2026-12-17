"""Build agreement routing around the two frozen CR7-DET classifiers."""

import json
from contextlib import closing
from pathlib import Path

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent


def build():
    registry = builtin_registry()
    color_example = json.loads((HERE / "color_and_layout.json").read_bytes())
    color_parameters = next(
        block["parameters"] for block in color_example["blocks"] if block["id"] == "classifier"
    )
    with closing(Graph.load(HERE / "project.json", registry)) as graph:
        source, texture = graph.blocks["steel_crops"], graph.blocks["classifier"]
        texture.name, texture.position = "Predict from surface texture", [345, -60]
        source.position = [0, 85]
        graph.example_note = ExampleNote(
            "Route real steel defect crops when two trained classifiers agree",
            "Compare fixed Surface texture and Color and layout models. Hold "
            "disagreements for review and audit agreed routes against the publisher labels.",
        )

        def add(kind, key, name, position, **parameters):
            block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
            block.name, block.position = name, list(position)
            return block

        color = add(
            texture.type_id, "color", "Predict from color and layout", (345, 285),
            **color_parameters,
        )
        color.exposed_outputs = texture.exposed_outputs.copy()
        equality = add(
            "inspect.verify_text", "agreement", "Require the same defect label", (735, 75),
            comparison="exact", trim=False,
        )
        equality.exposed_inputs = ["text", "expected"]
        equality.input_failure_policies = {"text": "reject_failed", "expected": "reject_failed"}
        final = add(
            "inspect.final_judgment", "judgment", "Record agreement or review", (1090, -170),
            fail_reason="classifier_disagreement",
            reason_message="Winning labels disagree. Review the defect crop.",
        )
        final.exposed_inputs, final.exposed_outputs = ["value"], ["judgment"]
        route = add(
            "flow.case", "route", "Send agreed crops or send to review", (1090, 75),
            cases=[1],
        )
        route.exposed_inputs, route.exposed_outputs = ["value", "selector"], ["case_1", "default"]
        thumb = add(
            "cv.resize", "review_size", "Prepare compact crop previews", (735, 430),
            width=192, height=192, interpolation="area",
        )
        filmstrip = add(
            "output.filmstrip_image", "filmstrip", "Show ticketed steel crops", (1090, 430),
        )
        filmstrip.exposed_outputs = []
        note = add(
            "layout.comment", "credits", "Agreed defect labels and review queue", (0, -290),
        )
        note.node_size = "large"
        note.description = (
            "CR7-DET v1, Shengquan Jiang and Xiaoyu Wang, 2024 (CC BY 4.0). "
            "https://doi.org/10.5281/zenodo.14264153. Two frozen profiles inspect the same crop. "
            "Case 1 routes agreed crops to the automatic branch; Default routes disagreements "
            "for review. Publisher labels are used for evaluation."
        )
        for a, output, b, input_ in (
            (source, "image", color, "image"),
            (texture, "label", equality, "text"),
            (color, "label", equality, "expected"),
            (equality, "checks", final, "value"),
            (equality, "count", route, "selector"),
            (source, "image", route, "value"),
            (source, "image", thumb, "image"),
            (thumb, "image", filmstrip, "image"),
        ):
            graph.connect(a.id, output, b.id, input_)
        graph.save(HERE / "agreement_routing.json")


if __name__ == "__main__":
    build()
