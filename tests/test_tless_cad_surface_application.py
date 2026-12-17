"""Check real measured coordinates and scan-to-CAD judgments after relocation."""

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

CASE = Path(__file__).resolve().parents[1] / "examples/applications/tless_cad_surface"


@pytest.mark.local_examples
@pytest.mark.parametrize(
    ("filename", "points", "support", "within", "p95_mm", "reasons"),
    [
        ("project.json", 1139, 0.988, 0.990, 4.86, set()),
        ("second_view.json", 943, 0.998, 0.996, 3.77, set()),
        ("pose_offset.json", 1139, 0.989, 0.051, 12.52, {"scan_mesh_tolerance"}),
        (
            "low_support.json", 1139, 0.297, 0.0, 17.69,
            {"scan_mesh_low_support", "scan_mesh_tolerance"},
        ),
    ],
)
def test_tless_scan_in_cad_frame(
    tmp_path, filename, points, support, within, p95_mm, reasons,
):
    moved = tmp_path / "tless"
    shutil.copytree(CASE, moved)
    provenance = json.loads((moved / "provenance.json").read_bytes())
    for name, reference in provenance["assets"].items():
        assert hashlib.sha256((moved / name).read_bytes()).hexdigest() == reference["sha256"]
    case = provenance["cases"][filename]
    frame = case["frame"]
    model = provenance["captures"][str(frame)]

    registry = builtin_registry()
    saved_as = tmp_path / "reopened.json"
    graph = Graph.load(moved / filename, registry)
    try:
        graph.save(saved_as)
    finally:
        graph.close()
    graph = Graph.load(saved_as, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        scan = graph.blocks["backproject"].last_result.outputs["cloud"]
        aligned = graph.blocks["align"].last_result.outputs["cloud"]
        assert scan.units == aligned.units == "mm"
        assert scan.frame == "primesense_camera" and aligned.frame == "tless_object_29"
        assert len(scan.points) == len(aligned.points) == points
        np.testing.assert_array_equal(scan.pixels, aligned.pixels)
        np.testing.assert_array_equal(scan.colors, aligned.colors)
        x, y = scan.pixels.astype(int).T
        depth = cv2.imread(str(moved / f"assets/depth/{frame:06d}.png"), cv2.IMREAD_UNCHANGED)
        color = cv2.imread(str(moved / f"assets/rgb/{frame:06d}.png"))
        mask = cv2.imread(str(moved / f"assets/mask_visib/{frame:06d}_000002.png"), 0)
        assert (depth[y, x] > 0).all() and (mask[y, x] != 0).all()
        np.testing.assert_array_equal(scan.colors, color[y, x, ::-1])
        k = model["cam_K"]
        z = depth[y, x].astype(float) * model["depth_scale"]
        measured = np.column_stack(((x - k[2]) * z / k[0], (y - k[5]) * z / k[4], z))
        np.testing.assert_allclose(scan.points, measured, atol=0.002)
        translation = np.asarray(model["cam_t_m2c_mm"]) + [0, 0, case["added_camera_z_mm"]]
        rotation = np.asarray(model["cam_R_m2c"]).reshape(3, 3)
        np.testing.assert_allclose(aligned.points, (measured - translation) @ rotation, atol=0.002)

        comparison = graph.blocks["compare"].last_result
        report = comparison.outputs["report"]
        assert report["support_fraction"] == pytest.approx(support, abs=0.005)
        assert report["in_tolerance_fraction"] == pytest.approx(within, abs=0.005)
        assert report["euclidean_m"]["p95_absolute"] * 1000 == pytest.approx(p95_mm, abs=0.05)
        assert {reason["code"] for reason in comparison.fail_reasons} == reasons
        assert {reason["code"] for reason in graph.blocks["judgment"].last_result.fail_reasons} == (
            reasons
        )
        assert comparison.passed is (not reasons)
        assert "Scan-to-mesh deviations" in comparison.graphics
        tickets = graph.ticket_results.snapshot()["tickets"]
        assert [(row["ticket"]["value"], row["status"]) for row in tickets] == [
            (f"{frame:06d}.png", "final_fail" if reasons else "final_pass"),
        ]
        filmstrip = graph.filmstrip.snapshot()
        assert [(row["filename"], row["state"]) for row in filmstrip] == [
            (f"{frame:06d}.png", "fail" if reasons else "pass"),
        ]
        assert filmstrip[0]["thumbnail"]
    finally:
        graph.close()
