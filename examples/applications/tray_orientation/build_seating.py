"""Build same-angle tray controls with a taught origin in each pocket."""

from build_example import ASSETS, CASES, CENTERS, HERE, part_cutout, render_tray, write_png

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote
from opencv_dataflow.toolblocks import ParameterBinding

CONTROLS = {
    "01_pass": None,
    "11_position_within": None,
    "12_position_shifted": "fixture.position_out_of_range",
    "05_near_rim": "fixture.footprint_clearance",
}
SHIFTS = {"11_position_within": (3, -2), "12_position_shifted": (9, 0)}


def main():
    part = part_cutout()
    x, y = CENTERS[0]
    for name, (dx, dy) in SHIFTS.items():
        locations = ((x + dx, y + dy), *CENTERS[1:])
        write_png(ASSETS / f"{name}.png", render_tray(part, CASES["01_pass"], locations))

    graph = Graph.load(HERE / "footprint_clearance.json", make_registry())
    try:
        source, tool, judge, overlay, review, note = (
            graph.blocks[key]
            for key in ("replay", "tray_check", "judge", "overlay", "review", "credits")
        )
        source.name = "Replay four pocket seating controls"
        source.parameters["paths"] = [f"assets/{name}.png" for name in CONTROLS]
        tool.name = "Verify seated part positions"
        tool.update_interface(
            tool.input_bindings, tool.output_bindings, graph,
            parameter_bindings={
                **tool.parameter_bindings,
                "position_tolerance": ParameterBinding("check", "position_tolerance"),
            },
        )
        tool.parameters.update(
            slots=[
                {**slot, "expected_origin": list(center)} for slot, center in zip(
                    tool.parameters["slots"], CENTERS, strict=True,
                )
            ],
            position_tolerance=5.0,
        )
        overlay.name = "Draw taught origins and measured offsets"
        review.name = "Review part seating on each ticket"
        note.description = (
            "T-LESS object 29, Hodaň et al., CC BY 4.0. The same photographed cutout is "
            "translated within A1 on the drawn tray. See SOURCES.md for the capture."
        )
        graph.example_note = ExampleNote(
            "Verify the seated position of each tray part",
            "A housing can clear its pocket and keep the correct angle after moving outside "
            "its taught position tolerance. Compare two shifts and a near-rim control.",
        )
        graph.validation_sets = [{
            "id": "tray_seating", "name": "Tray position controls",
            "source": source.id, "judgment": judge.id, "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {"id": name, "path": f"assets/{name}.png",
                 "expectation": "must_fail" if reason else "must_pass",
                 **({"preferred_fail_reason": reason} if reason else {})}
                for name, reason in CONTROLS.items()
            ],
        }]
        validity = validate_graph(graph)
        if not validity["valid"]:
            raise ValueError(validity["issues"])
        graph.save(HERE / "seating.json")
    finally:
        graph.close()


if __name__ == "__main__":
    main()
