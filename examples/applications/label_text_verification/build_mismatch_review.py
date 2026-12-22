"""Expose exact text disagreements on the saved photographed-label replay."""

from pathlib import Path

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent


def build():
    graph = Graph.load(HERE / "project.json", make_registry())
    try:
        inner = graph.blocks["label_check"].graph
        compare = inner.blocks["compare"]
        compare.parameters["diagnose_differences"] = True
        compare.name = "Compare text and mark the disagreeing words"
        compare.exposed_inputs.append("words")
        compare.exposed_outputs.append("result_graphics")
        overlay = inner.blocks["overlay"]
        overlay.exposed_inputs.append("graphics_3")
        inner.connect("ocr", "words", compare.id, "words")
        inner.connect(compare.id, "result_graphics", overlay.id, "graphics_3")

        graph.blocks["review"].name = "Show the compared text and disagreeing words"
        graph.blocks["credits"].description += (
            " Diagnostic review compares the reads literally after whitespace normalization. "
            "A red word box marks the text that differs from the decoded barcode."
        )
        graph.example_note = ExampleNote(
            "Locate OCR and barcode disagreements on photographed labels",
            "Review the reported normalized spans and the OCR word boxes on the camera image. "
            "The character-level diagnosis retains the exact-match ticket decision.",
        )
        validation_set = graph.validation_sets[0]
        validation_set["id"] = "tracking_label_mismatch_review"
        validation_set["name"] = "Tracking label mismatch review"
        for case in validation_set["cases"]:
            if case["id"] == "IMG_9591":
                case["expectation"] = "must_fail"
                case["preferred_fail_reason"] = "label_text_mismatch"

        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "mismatch_review.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build()
