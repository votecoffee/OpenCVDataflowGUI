"""Native hull parity, overlap, boundaries, and calibrated example replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

morphology = pytest.importorskip("skimage.morphology")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
IMAGE = EXAMPLES / "skimage tools/convex_hull_masks/convex_hull_masks.json"
VOLUME = EXAMPLES / "SimpleITK Tools/convex_hull_volume/convex_hull_volume.json"


def block(mode, **parameters):
    return builtin_registry().create(f"skimage.convex_hull_{mode}", parameters=parameters)


@pytest.mark.parametrize(
    "offset,include", [(True, True), (True, False), (False, True), (False, False)]
)
def test_single_hull_matches_native_pixel_boundary_modes(offset, include):
    mask = np.zeros((15, 21), dtype=np.uint16)
    mask[2:12, 4] = 1200
    mask[8:12, 4:17] = 1200
    mask[5, 13] = 10000
    tool = block("image", offset_coordinates=offset, include_borders=include)
    result = tool.execute({"image": mask})
    assert result is not None, tool.error
    expected = morphology.convex_hull_image(
        mask, offset_coordinates=offset, include_borders=include
    )
    np.testing.assert_array_equal(result.outputs["mask"] != 0, expected)
    np.testing.assert_array_equal(result.outputs["added"] != 0, expected & (mask == 0))
    assert result.outputs["mask"].dtype == np.uint8


@pytest.mark.parametrize("connectivity,rank", [("4", 1), ("8", 2)])
def test_component_crops_match_native_union_and_report_overlap(connectivity, rank):
    mask = np.zeros((24, 35), bool)
    mask[3:20, 4] = mask[3:20, 17] = mask[19, 4:18] = True
    mask[9:13, 9:12] = True
    mask[9:13, 24:27] = mask[13:16, 27:30] = True
    tool = block("object", connectivity=connectivity)
    result = tool.execute({"image": mask})
    assert result is not None, tool.error
    expected = morphology.convex_hull_object(mask, connectivity=rank)
    np.testing.assert_array_equal(result.outputs["mask"] != 0, expected)
    overlap = np.zeros_like(mask)
    overlap[9:13, 9:12] = True
    np.testing.assert_array_equal(result.outputs["overlap"] != 0, overlap)
    assert result.outputs["info"]["object_count"] == (4 if connectivity == "4" else 3)


def test_selection_controls_support_and_optional_output_clipping():
    source = np.zeros((15, 25), np.uint8)
    source[5:9, 3:7] = source[5:9, 17:21] = source[1:3, 10:13] = 255
    scope = np.zeros_like(source)
    scope[5:9, 3:7] = scope[5:9, 17:21] = 255
    spatial = frame([25, 15], "camera")
    ticket = TicketClock().issue("camera")
    payload = {"spatial": spatial, "ticket": ticket}
    inputs = {"image": ValuePacket(source, payload), "mask": ValuePacket(scope, payload)}
    tool = block("image")
    result = tool.execute(inputs)
    assert result is not None, tool.error
    assert result.outputs["mask"][6, 12] == 255
    assert result.outputs["mask"][1, 10] == 0
    assert result.payloads["mask"]["ticket"] == ticket
    assert result.payloads["mask"]["spatial"] == spatial
    clipped = block("image", clip_to_selection=True)
    result = clipped.execute(inputs)
    assert result is not None, clipped.error
    np.testing.assert_array_equal(result.outputs["mask"], scope)


def test_empty_degenerate_and_bounded_object_grids(monkeypatch):
    mask = np.zeros((12, 16), np.uint8)
    image = block("image")
    objects = block("object")
    for tool in (image, objects):
        result = tool.execute({"image": mask})
        assert result is not None, tool.error
        assert result.outputs["info"]["hull_pixels"] == 0
    mask[4, 4:11] = 255
    centers = block("image", offset_coordinates=False)
    result = centers.execute({"image": mask})
    assert result is not None, centers.error
    assert result.outputs["info"]["degenerate"]
    assert not result.outputs["mask"].any()
    result = image.execute({"image": mask})
    assert result is not None, image.error
    np.testing.assert_array_equal(result.outputs["mask"], mask)
    mask[1, 2] = mask[8, 13] = 255
    monkeypatch.setattr("opencv_dataflow.skimage_hulls._MAX_OBJECTS", 2)
    assert objects.execute({"image": mask}) is None
    assert "Too many objects" in objects.error


@pytest.mark.parametrize("offset", [True, False])
def test_calibrated_voxel_hull_matches_native_on_oblique_shape(offset):
    sitk = pytest.importorskip("SimpleITK")
    mask = np.zeros((14, 18, 24), np.uint8)
    mask[3:6, 4:8, 3:7] = 1
    mask[8:11, 9:14, 15:20] = 1
    native = sitk.GetImageFromArray(mask)
    native.SetSpacing((0.5, 0.7, 1.8))
    native.SetOrigin((8.0, -9.0, 5.0))
    native.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    tool = block("volume", offset_coordinates=offset, tolerance=1e-8)
    result = tool.execute({"image": MedicalImage(native)})
    assert result is not None, tool.error
    expected = morphology.convex_hull_image(mask, offset_coordinates=offset, tolerance=1e-8)
    hull, added = (result.outputs[key].image for key in ("mask", "added"))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(hull), expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(added), expected & (mask == 0))
    assert all(same_geometry(native, output, tolerance=0) for output in (hull, added))


def test_volume_reports_coplanar_centers_and_guards_work(monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    data = np.zeros((13, 15, 17), np.uint8)
    data[5, 3:9, 2:8] = 1
    tool = block("volume")
    result = tool.execute({"image": MedicalImage(sitk.GetImageFromArray(data))})
    assert result is not None, tool.error
    assert result.outputs["info"]["degenerate"]
    assert result.outputs["info"]["hull_voxels"] == 0
    data[6:9, 3:9, 2:8] = 1
    monkeypatch.setattr("opencv_dataflow.skimage_hulls._MAX_FACET_VOXELS", 1)
    assert tool.execute({"image": MedicalImage(sitk.GetImageFromArray(data))}) is None
    assert "work limit" in tool.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_image_example_keeps_global_and_per_object_results(profile):
    graph = Graph.load(IMAGE, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        global_hull = graph.blocks["global"].last_result
        per_object = graph.blocks["objects"].last_result
        assert global_hull.outputs["info"]["added_pixels"] == 2457
        assert per_object.outputs["info"]["added_pixels"] == 1327
        assert per_object.outputs["info"]["overlap_pixels"] == 42
        assert global_hull.outputs["mask"][30, 66] == 255
        assert per_object.outputs["mask"][30, 66] == 0
        assert bool(per_object.drawings) == (profile == "debug")
    finally:
        graph.close()


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_volume_example_reconstructs_rectangular_span_and_previews_slice(profile):
    sitk = pytest.importorskip("SimpleITK")
    graph = Graph.load(VOLUME, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        result = graph.blocks["hull"].last_result
        expected_hull = np.zeros((13, 16, 24), np.uint8)
        expected_hull[3:10, 4:12, 3:20] = 1
        native = result.outputs["mask"].image
        np.testing.assert_array_equal(sitk.GetArrayFromImage(native), expected_hull)
        np.testing.assert_array_equal(
            graph.blocks["slice"].last_result.outputs["image"], expected_hull[6]
        )
        original = graph.blocks["source"].last_result.outputs["image"].image
        assert same_geometry(native, original, tolerance=0)
        assert result.outputs["info"]["added_voxels"] == 392
    finally:
        graph.close()
