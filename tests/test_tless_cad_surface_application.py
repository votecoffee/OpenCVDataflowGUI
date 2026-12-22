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


@pytest.mark.local_examples
@pytest.mark.parametrize(("name", "valid", "gap", "reasons"), [
    ("depth_coverage", 18234, 4, set()),
    ("depth_local_gap", 17634, 600, {"depth_return_contiguous_gap"}),
    ("depth_dropout", 13685, 4549, {"depth_return_coverage", "depth_return_contiguous_gap"}),
])
def test_tless_depth_return_coverage_before_surface_comparison(tmp_path, name, valid, gap, reasons):
    moved = tmp_path / "tless"
    shutil.copytree(CASE, moved)
    filename = f"{name}.json"
    provenance = json.loads((moved / "depth_coverage_provenance.json").read_bytes())
    control = provenance["cases"][filename]
    expected_sha = control["depth_sha256"]
    assert hashlib.sha256((moved / control["depth_path"]).read_bytes()).hexdigest() == expected_sha
    if control["zeroed_xyxy_end_exclusive"] is not None:
        expected_depth = cv2.imread(str(moved / "assets/depth/000220.png"), cv2.IMREAD_UNCHANGED)
        x0, y0, x1, y1 = control["zeroed_xyxy_end_exclusive"]
        expected_depth[y0:y1, x0:x1] = 0
        actual_depth = cv2.imread(str(moved / control["depth_path"]), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(actual_depth, expected_depth)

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
        coverage = graph.blocks["coverage"].last_result
        report = coverage.outputs["report"]
        assert report["valid_pixels"] == valid
        assert report["selected_pixels"] == 18238
        assert report["largest_missing_component_pixels"] == gap
        assert np.count_nonzero(coverage.outputs["missing_mask"]) == 18238 - valid
        assert coverage.passed is (not reasons)
        assert graph.blocks["compare"].last_result.passed
        final = graph.blocks["judgment"].last_result
        assert {reason["code"] for reason in final.fail_reasons} == reasons
        assert final.final_judgment is (not reasons)
        [ticket] = graph.ticket_results.snapshot()["tickets"]
        assert ticket["status"] == ("final_fail" if reasons else "final_pass")
        overlay = graph.blocks["gap_overlay"].last_result
        assert overlay.message.startswith("Overlaid 1 layers")
        [filmstrip_row] = graph.filmstrip.snapshot()
        assert filmstrip_row["state"] == ("fail" if reasons else "pass")
        assert filmstrip_row["thumbnail"]
    finally:
        graph.close()


@pytest.mark.local_examples
def test_tless_work_range_reports_positive_outliers_and_filters_cad_scan_after_save_as(tmp_path):
    case = tmp_path / "relocated"
    shutil.copytree(CASE, case)
    saved = tmp_path / "work range.json"
    registry = builtin_registry()
    original_graph = Graph.load(case / "depth_work_range.json", registry)
    try:
        original_graph.save(saved)
    finally:
        original_graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        for name, points, excluded in (
            ("000220.png", 1139, 0),
            ("work_range_wrong_returns.png", 1104, 600),
        ):
            graph.run()
            coverage = graph.blocks["coverage"].last_result
            report = coverage.outputs["report"]
            distance = report["work_range"]
            assert report["selected_pixels"] == 18238
            assert report["missing_pixels"] == 4 and distance["available_pixels"] == 18234
            assert report["valid_pixels"] == 18234 - excluded
            assert report["coverage"] >= 0.95
            assert distance["too_near_pixels"] == distance["too_far_pixels"] == excluded // 2
            assert distance["largest_out_of_range_component_pixels"] == excluded
            assert np.count_nonzero(coverage.outputs["out_of_range_mask"]) == excluded
            assert np.count_nonzero(coverage.outputs["missing_mask"]) == 4
            cloud = graph.blocks["backproject"].last_result.outputs["cloud"]
            assert len(cloud.points) == points
            x, y = cloud.pixels.astype(int).T
            assert np.all(coverage.outputs["valid_mask"][y, x])
            assert not np.any(coverage.outputs["out_of_range_mask"][y, x])
            assert graph.blocks["compare"].last_result.passed
            final = graph.blocks["judgment"].last_result
            assert final.payloads["judgment"]["ticket"]["value"] == name
            assert final.final_judgment is (excluded == 0)
            assert {reason["code"] for reason in final.fail_reasons} == (
                {"depth_return_contiguous_out_of_range"} if excluded else set()
            )
            overlay = graph.blocks["gap_overlay"].last_result
            assert overlay.message.startswith(f"Overlaid {2 if excluded else 1} layers")
            assert "skipped 0" in overlay.message
        assert [(row["filename"], row["state"]) for row in graph.filmstrip.snapshot()] == [
            ("000220.png", "pass"), ("work_range_wrong_returns.png", "fail"),
        ]
    finally:
        graph.close()
