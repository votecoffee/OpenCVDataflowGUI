"""Create equal-coverage gaps on a measured WISDOM floor in the datum grid."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from build_floor_witnesses import ASSETS, HERE, WITNESSES

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

CONTROLS = {
    "datum_scattered_depth.png": ([(x, y) for y in (1, 3, 5) for x in (3, 9, 15)], None),
    "datum_cluster_depth.png": (
        [(x, y) for y in range(2, 5) for x in range(8, 11)],
        "cloud_datum_unobserved_patch_above_limit",
    ),
}


def configure(graph, registry, step):
    keep = {"credit", "depth", "fit", "camera", "plane", "color"}
    for key in list(graph.blocks):
        if key not in keep:
            graph.remove(key)

    def add(kind, key, name, position, *, inputs, outputs, **parameters):
        block = registry.create(kind, block_id=key, parameters=parameters)
        block.name, block.position = name, list(position)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        return graph.add(block)

    graph.blocks["plane"].exposed_outputs = ["plane", "report"]
    graph.blocks["plane"].preview_output = ""
    graph.blocks["depth"].name = "Replay measured floor and depth gaps"
    graph.blocks["credit"].description = (
        "WISDOM-Real test frame 140, UC Berkeley, CC BY 4.0. Fit one floor patch "
        "and inspect a separate metric footprint. See the example README."
    )
    add(
        "region.shape", "witness", "Select the held-out floor patch", (695, 415),
        inputs=("image",), outputs=("region",), rectangle=list(WITNESSES[0]),
    )
    add(
        "3d.depth_cloud", "scan", "Backproject the held-out floor", (1045, 395),
        inputs=("depth", "image", "camera", "region"), outputs=("cloud",),
        sample_step=1, units_per_sample=step,
    )
    grid = add(
        "3d.cloud_datum", "grid", "Check total coverage and the largest gap", (1390, 255),
        inputs=("cloud", "datum"), outputs=("coverage_mask", "report", "result_graphics"),
        u_min_m=-0.07, u_max_m=0.03, v_min_m=0.095, v_max_m=0.135,
        grid_width=20, grid_height=8, minimum_coverage=0.94, maximum_unobserved_patch_cells=2,
        negative_tolerance_m=0.005, positive_tolerance_m=0.005,
    )
    grid.preview_output = "coverage_mask"
    add(
        "inspect.final_judgment", "judge", "Record the datum coverage verdict", (1730, 70),
        inputs=("value",), outputs=("judgment",),
    )
    add(
        "cv.overlay_result_graphics", "review", "Outline a gap beyond the limit", (1730, 325),
        inputs=("image", "graphics_1"), outputs=("image",),
    )
    add(
        "output.filmstrip_image", "filmstrip", "Review the datum coverage grid", (2075, 325),
        inputs=("image",), outputs=("image",),
    )
    for wire in (
        ("depth", "image", "witness", "image"),
        ("depth", "image", "scan", "depth"),
        ("color", "image", "scan", "image"),
        ("camera", "camera", "scan", "camera"),
        ("witness", "region", "scan", "region"),
        ("scan", "cloud", "grid", "cloud"),
        ("plane", "plane", "grid", "datum"),
        ("grid", "report", "judge", "value"),
        ("grid", "coverage_mask", "review", "image"),
        ("grid", "result_graphics", "review", "graphics_1"),
        ("review", "image", "filmstrip", "image"),
    ):
        graph.connect(*wire)


def build_assets(graph, base):
    raw = (ASSETS / "depth.png").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != base["cropped_png_sha256"]["depth.png"]:
        raise ValueError("The reviewed WISDOM depth image has changed")
    depth = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    graph.run()
    grid = graph.blocks["grid"].last_result
    if grid is None or not grid.passed or grid.outputs["report"]["coverage"] != 1:
        raise ValueError("The baseline measured floor must cover the full datum grid")
    report = grid.outputs["report"]
    cloud = graph.blocks["scan"].last_result.outputs["cloud"]
    basis = np.column_stack([report[key] for key in ("u_axis_cloud", "v_axis_cloud")])
    u, v = ((cloud.points - report["origin_cloud_m"]) @ basis).T
    low_u, _, _, high_v = report["uv_window_m"]
    pitch_u, pitch_v = report["cell_pitch_m"]
    provenance = {
        "dataset": base["dataset"], "license": base["license"], "frame": base["frame"],
        "source_depth_sha256": digest, "uv_window_m": report["uv_window_m"],
        "grid_size": report["grid_size"], "cell_pitch_m": report["cell_pitch_m"],
        "controls": {},
    }
    epsilon_m = 1e-7
    for name, (cells, _) in CONTROLS.items():
        removed = np.zeros(len(u), bool)
        for col, row in cells:
            u_min, v_max = low_u + col * pitch_u, high_v - row * pitch_v
            removed |= (
                (u >= u_min - epsilon_m) & (u <= u_min + pitch_u + epsilon_m)
                & (v >= v_max - pitch_v - epsilon_m) & (v <= v_max + epsilon_m)
            )
        pixels = depth.copy()
        px, py = cloud.pixels[removed].T
        pixels[py, px] = 0
        ok, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Could not encode {name}")
        output = encoded.tobytes()
        (ASSETS / name).write_bytes(output)
        provenance["controls"][name] = {
            "removed_grid_cells_xy": cells, "zeroed_depth_pixels": int(removed.sum()),
            "sha256": hashlib.sha256(output).hexdigest(),
        }
    (HERE / "datum_coverage_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def main():
    base = json.loads((HERE / "provenance.json").read_bytes())
    registry = make_registry()
    graph = Graph.load(HERE / "project.json", registry)
    try:
        configure(graph, registry, base["depth_m_per_code"])
        build_assets(graph, base)
        cases = {"depth.png": None, **{name: code for name, (_, code) in CONTROLS.items()}}
        graph.blocks["depth"].parameters.update(
            path="", paths=[f"assets/{name}" for name in cases], source_mode="files",
        )
        graph.example_note = ExampleNote(
            "Find a connected gap in a real datum footprint",
            "Compare scattered and adjacent unobserved cells on the same measured floor. "
            "Both controls retain equal overall coverage and only the cluster fails.",
        )
        graph.validation_sets = [{
            "id": "datum_gap_controls", "name": "WISDOM datum gap controls",
            "source": "depth", "judgment": "judge", "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {"id": Path(name).stem, "path": f"assets/{name}",
                 "expectation": "must_fail" if reason else "must_pass",
                 **({"preferred_fail_reason": reason} if reason else {})}
                for name, reason in cases.items()
            ],
        }]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "datum_coverage.json")
    finally:
        graph.close()


if __name__ == "__main__":
    main()
