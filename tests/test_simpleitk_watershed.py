"""Check typed medical watershed against direct SimpleITK calls."""

import numpy as np
import pytest

from opencv_dataflow.payloads import NO_VALUE, ValuePacket, metadata
from opencv_dataflow.run_profiles import PROFILES
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.simpleitk_watershed import MedicalWatershed, MedicalWatershedMarkers
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def surface_volume():
    z, y, x = np.ogrid[:5, :12, :16]
    a = (x - 4) ** 2 + (y - 5) ** 2
    b = (x - 11) ** 2 + (y - 6) ** 2
    native = sitk.GetImageFromArray(np.minimum(a, b) + z)
    native.SetSpacing((0.75, 1.0, 2.0))
    native.SetOrigin((11, 25, 40))
    native.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    native.SetMetaData("fixture", "two basins")
    return native


def test_watershed_matches_native_basins_and_keeps_geometry_with_review_hidden():
    native = surface_volume()
    block = MedicalWatershed(parameters={
        "surface": "intensity", "level": 0.25, "connectivity": "full",
        "mark_watershed_line": False,
    })
    block.exposed_outputs.remove("review")
    result = block.execute({"image": MedicalImage(native)})
    assert result is not None, block.error
    labels = result.outputs["image"].image
    expected = sitk.MorphologicalWatershed(
        sitk.Cast(native, sitk.sitkFloat64), level=0.25,
        fullyConnected=True, markWatershedLine=False,
    )
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(labels),
                                  sitk.GetArrayViewFromImage(expected))
    assert labels.GetDirection() == native.GetDirection()
    assert labels.GetSpacing() == native.GetSpacing()
    assert labels.GetOrigin() == native.GetOrigin()
    assert labels.GetMetaData("fixture") == "two basins"
    assert result.outputs["review"] is NO_VALUE
    assert not result.outputs["info"]["seeded"]


def test_marker_watershed_keeps_ids_and_ticket_from_oriented_physical_grid():
    native = surface_volume()
    clock = TicketClock()
    ticket = clock.issue("source")
    image = ValuePacket(MedicalImage(native), {"ticket": ticket})
    indices = [(4, 5, 2), (11, 6, 2)]
    points = [list(native.TransformIndexToPhysicalPoint(i)) for i in indices]
    ids = [7, 130_003]
    painter = MedicalWatershedMarkers(parameters={
        "coordinate_space": "physical", "seeds_xyz": [[i, p] for i, p in zip(ids, points)],
    })
    painted = painter.execute({"image": image})
    markers = painted.outputs["image"]
    assert painted.outputs["info"]["marker_voxels"] == 2
    assert markers.image[indices[0]] == ids[0] and markers.image[indices[1]] == ids[1]

    block = MedicalWatershed(parameters={"surface": "intensity", "review_slice": 2})
    result = block.execute({"image": image, "markers": markers})
    assert result is not None, block.error
    labels = result.outputs["image"].image
    expected = sitk.MorphologicalWatershedFromMarkers(
        sitk.Cast(native, sitk.sitkFloat64), markers.image, markWatershedLine=True
    )
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(labels),
                                  sitk.GetArrayViewFromImage(expected))
    assert result.outputs["info"]["label_count"] == 2
    assert result.outputs["info"]["zero_voxels"] > 0
    assert labels[indices[0]] == ids[0] and labels[indices[1]] == ids[1]
    assert result.outputs["review"].shape == (12, 16, 3)
    assert metadata(result.outputs["review"])["ticket"] == ticket

    wrong = ValuePacket(markers, {"ticket": clock.issue("source")})
    assert block.execute({"image": image, "markers": wrong}) is None
    assert "different tickets" in block.error


def test_watershed_rejects_zero_markers_bad_indices_and_displaced_grids():
    native = surface_volume()
    source = MedicalImage(native)
    painter = MedicalWatershedMarkers(parameters={
        "seeds_xyz": [[1, [4, 5, 2]], [2, [4, 5, 2]]],
    })
    assert painter.execute({"image": source}) is None
    assert "same voxel" in painter.error
    painter.parameters["seeds_xyz"] = [[1, [2, -1, 2]]]
    assert painter.execute({"image": source}) is None
    assert "outside" in painter.error

    markers = sitk.Image(native.GetSize(), sitk.sitkUInt32)
    markers.CopyInformation(native)
    block = MedicalWatershed(parameters={"surface": "intensity"})
    assert block.execute({"image": source, "markers": MedicalImage(markers)}) is None
    assert "nonzero seed" in block.error
    markers[0, 0, 0] = 1
    markers.SetOrigin((5, 25, 40))
    assert block.execute({"image": source, "markers": MedicalImage(markers)}) is None
    assert "exact physical grid" in block.error


def test_two_dimensional_watershed_produces_a_wired_review_in_lean_profile():
    plane = sitk.GetImageFromArray(np.arange(30, dtype=np.uint8).reshape(5, 6))
    input_image = MedicalImage(plane)
    painter = MedicalWatershedMarkers(parameters={"seeds_xyz": [[1, [1, 1]], [2, [4, 3]]]})
    markers = painter.execute({"image": input_image}).outputs["image"]
    block = MedicalWatershed(parameters={"mark_watershed_line": False})
    block.run_profile = PROFILES["lean"]
    result = block.execute({"image": input_image, "markers": markers})
    assert result is not None, block.error
    assert result.outputs["image"].image.GetDimension() == 2
    assert result.outputs["review"].shape == (5, 6, 3)
    assert result.outputs["info"]["zero_voxels"] == 0
