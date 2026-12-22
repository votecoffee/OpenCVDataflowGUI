"""Build the seeded footprint ToolBlock and review it on real VisA photographs."""

import argparse
import json

from build_example import HERE, add, prepared_name
from build_localization_review import build_review

from opencv_dataflow.assistant_api import ProjectSession, make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock


def build_refiner(registry):
    graph = Graph()
    support = add(graph, registry, "flow.split", "support", "Share inspected area", (0, 110))
    support.exposed_outputs = ["branch_1", "branch_2"]
    seeds = add(
        graph, registry, "cv.bitwise", "seeds", "Keep seeds in inspected area",
        (320, 195), operation="and",
    )
    seeds.exposed_inputs = ["image_a", "image_b"]
    weak = add(
        graph, registry, "cv.threshold", "weak", "Keep weaker supported contrast",
        (320, -70), value=14.0,
    )
    weak.exposed_inputs, weak.exposed_outputs = ["image", "mask"], ["image"]
    domain = add(
        graph, registry, "cv.bitwise", "domain", "Include every confirmed seed",
        (640, 0), operation="or",
    )
    domain.exposed_inputs = ["image_a", "image_b"]
    growth = add(
        graph, registry, "cv.morph_reconstruct", "growth", "Grow only connected pixels",
        (960, 170), maximum_iterations=128,
    )
    graph.connect(support.id, "branch_1", weak.id, "mask")
    graph.connect(support.id, "branch_2", seeds.id, "image_b")
    graph.connect(weak.id, "image", domain.id, "image_a")
    graph.connect(seeds.id, "image", domain.id, "image_b")
    graph.connect(seeds.id, "image", growth.id, "marker")
    graph.connect(domain.id, "image", growth.id, "image")
    tool = ToolBlock(
        graph,
        {
            "contrast_map": Binding(weak.id, "image"),
            "inspection_mask": Binding(support.id, "value"),
            "seed_mask": Binding(seeds.id, "image_a"),
        },
        {"mask": Binding(growth.id, "image"), "steps": Binding(growth.id, "iterations")},
        parameter_bindings={
            "weak_contrast": ParameterBinding(weak.id, "value"),
            "connectivity": ParameterBinding(growth.id, "connectivity"),
            "maximum_iterations": ParameterBinding(growth.id, "maximum_iterations"),
        },
        block_id="refine",
    )
    tool.name = "Grow defect footprints from confirmed cores"
    tool.description = (
        "Grow supported weak contrast from confirmed seeds inside the inspected area. "
        "Supply the contrast response, inspectable area, and accepted seeds on the same grid."
    )
    tool.preview_output = "mask"
    return tool


def mask_metrics(measured):
    samples = measured["sample_pixels"]
    hits = measured["intersection_pixels"]
    return {
        "mask_pixels": samples, "overlap_pixels": hits, "extra_pixels": samples - hits,
        "iou": round(measured["iou"], 6),
    }


def evaluate(paths):
    rows = []
    with ProjectSession.open(HERE / "footprint_refinement.json") as session:
        graph = session.graph
        if not validate_graph(graph)["valid"]:
            raise ValueError("Invalid footprint review project")
        for path in paths:
            graph.run()
            initial = graph.blocks["localization"].last_result.outputs["measurements"]
            refined = graph.blocks["grown"].last_result.outputs["measurements"]
            result = graph.blocks["refine"].last_result
            final = graph.blocks["final"].last_result.outputs["judgment"]
            rows.append({
                "image": path.rsplit("/", 1)[-1],
                "inspection_pass": final["passed"],
                "steps": result.outputs["steps"],
                "label_pixels": initial["reference_pixels"],
                "baseline": mask_metrics(initial),
                "refined": mask_metrics(refined),
            })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Run and update the review metrics")
    args = parser.parse_args()
    manifest = json.loads((HERE / "source_manifest.json").read_bytes())
    paths = [
        f"assets/localization/{prepared_name(row)}"
        for row in manifest["selection"]
        if row["split"] == "test" and row["mask"]
    ]
    registry = make_registry()
    refiner = build_refiner(registry)
    refiner.export(HERE / "toolblocks/seeded_footprint_refinement.toolblock.json")
    build_review(registry, paths, refinement=refiner)
    if args.report:
        (HERE / "footprint_evaluation.json").write_text(
            json.dumps({"cases": evaluate(paths)}, indent=2) + "\n",
            encoding="utf-8", newline="\n",
        )
