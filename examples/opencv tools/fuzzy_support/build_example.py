"""Build a partial restoration pass and send its unresolved mask downstream."""

import argparse
import shutil
from pathlib import Path

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    source_assets = Path(__file__).resolve().parents[1] / "fuzzy_restoration/assets"
    for name in ("clean.png", "damaged.png"):
        shutil.copyfile(source_assets / name, assets / name)

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, list(position)
        return block

    try:
        note = add("layout.comment", "note", "Keep track of unsupported pixels", (20, -245))
        note.node_size = "large"
        note.description = (
            "Run Once. One pass repairs only part of the hole. The next block uses its unsupported "
            "mask to finish, and the lower branch shows the equivalent iterative repair."
        )
        source = add(
            "input.file",
            "source",
            "Ramp with a 7 × 7 hole",
            (20, 100),
            path="assets/damaged.png",
            path_base="project",
            color_format="gray",
        )
        source.exposed_outputs = ("image",)
        region = add("region.shape", "region", "Known hole", (260, 365), rectangle=[36, 25, 7, 7])
        region.exposed_outputs = ("region",)
        partial = add(
            "cv.fuzzy_inpaint",
            "partial",
            "One pass · partial repair",
            (520, 50),
            algorithm="one_step",
            radius=2,
            incomplete_policy="emit_partial",
        )
        partial.exposed_outputs = ("image", "unsupported_mask", "repair_mask", "report")
        add(
            "cv.fuzzy_inpaint",
            "resume",
            "Finish the remaining holes",
            (805, 50),
            algorithm="iterative",
            radius=3,
            maximum_radius=4,
        )
        full = add(
            "cv.fuzzy_inpaint",
            "full",
            "All passes in one block",
            (520, 380),
            algorithm="iterative",
            radius=2,
            maximum_radius=4,
        )
        full.exposed_outputs += ["repair_pass", "complete"]
        graph.connect("source", "image", "region", "image")
        for key in ("partial", "full"):
            graph.connect("source", "image", key, "image")
            graph.connect("region", "region", key, "region")
        graph.connect("partial", "image", "resume", "image")
        graph.connect("partial", "unsupported_mask", "resume", "mask")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / "fuzzy_support.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
