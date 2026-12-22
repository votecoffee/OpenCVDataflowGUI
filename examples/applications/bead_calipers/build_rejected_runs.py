"""Build a consecutive-rejection replay from three unchanged weld captures."""

from pathlib import Path

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
FAILURE = "bead_rejected_run_above_maximum"


def main():
    graph = Graph.load(HERE / "guided_search.json", make_registry())
    try:
        source, calipers, judge, review = (
            graph.blocks[key] for key in ("source", "calipers", "judge", "review")
        )
        calipers.parameters.update(
            min_width=131,
            max_width=135,
            min_pass_fraction=0.55,
            maximum_rejected_run=1,
        )
        calipers.exposed_outputs = [
            "measurements", "pass_fraction", "longest_gap", "longest_rejected_run", "overlay",
        ]
        calipers.name = "Check the width and consecutive rejects"
        judge.name = "Record the weld verdict"
        review.name = "Show adjacent rejected scans"
        graph.example_note = ExampleNote(
            "Consecutive rejected caliper scans",
            "Compare three unchanged weld photographs. Two frames have the same passing "
            "fraction, and only the frame with adjacent rejected widths fails the run limit.",
        )
        first, second, third = source.parameters["paths"]
        source.parameters["paths"] = [second, third, first]
        graph.validation_sets = [{
            "id": "weld_rejected_runs",
            "name": "Weld consecutive rejection controls",
            "source": source.id,
            "judgment": judge.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {"id": Path(p).stem, "path": p, "expectation": "must_pass"}
                for p in (second, third)
            ] + [{
                "id": Path(first).stem, "path": first, "expectation": "must_fail",
                "preferred_fail_reason": FAILURE,
            }],
        }]
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(HERE / "rejected_runs.json")
    finally:
        graph.close()


if __name__ == "__main__":
    main()
