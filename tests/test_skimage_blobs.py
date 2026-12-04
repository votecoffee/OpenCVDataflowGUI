"""Native blob parity, approximate sizes, and physical volume coordinates."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.objects import validate_collection
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.tickets import TicketClock

feature = pytest.importorskip("skimage.feature")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/scale_space_blobs/scale_space_blobs.json"
)
VOLUME_PROJECT = PROJECT.parent.parent / "volume_blobs/volume_blobs.json"


def tool(kind, **parameters):
    return builtin_registry().create(f"skimage.{kind}", parameters=parameters)


@pytest.mark.parametrize("kind", ["blob_log", "blob_dog"])
def test_anisotropic_negative_blob_uses_native_sigma_and_source_geometry(kind):
    y, x = np.mgrid[:69, :83]
    values = -np.exp(-0.5 * (((x - 33) / 6) ** 2 + ((y - 41) / 2.5) ** 2))
    spatial = frame([83, 69], "calibrated_image")
    ticket = TicketClock().issue("fixture")
    mask = np.zeros(values.shape, dtype=np.uint8)
    mask[40:43, 32:35] = 255
    method_options = (
        {"num_sigma": 8, "log_scale": True} if kind == "blob_log" else {"sigma_ratio": 1.2}
    )
    block = tool(
        kind,
        polarity="dark",
        sigma_mode="per_axis",
        min_sigma_axes=[3, 1],
        max_sigma_axes=[10, 4],
        threshold=0.14,
        exclude_border_axes=[5, 3],
        **method_options,
    )
    native = getattr(feature, kind)(
        -values,
        min_sigma=(1, 3),
        max_sigma=(4, 10),
        threshold=0.14,
        exclude_border=(3, 5),
        **method_options,
    )
    result = block.execute(
        {"image": ValuePacket(values, {"spatial": spatial, "ticket": ticket}), "mask": mask}
    )
    assert result is not None, block.error
    assert len(native) == 1
    result_collection = result.outputs["collection"]
    validated = validate_collection(result_collection)
    assert validated["kind"] == "ellipses"
    assert validated["context"]["spatial"] == spatial
    assert result.payloads["collection"]["ticket"] == ticket
    row = validated["items"][0]
    np.testing.assert_allclose(row["geometry"]["center"], native[0, [1, 0]])
    np.testing.assert_allclose(
        [row["metrics"]["sigma_x"], row["metrics"]["sigma_y"]],
        native[0, [3, 2]],
    )
    np.testing.assert_allclose(row["geometry"]["axis_lengths"], native[0, [3, 2]] * np.sqrt(8))
    assert len(result.drawings["blob scale estimates"].objects) == 1


@pytest.mark.parametrize("method", ["blob_log", "blob_dog"])
def test_volume_native_centers_on_anisotropic_rotated_grid(method):
    sitk = pytest.importorskip("SimpleITK")
    z, y, x = np.mgrid[:29, :35, :43]
    values = np.exp(-0.5 * ((x - 20) ** 2 + (y - 16) ** 2 + (z - 12) ** 2) / 9)
    volume = sitk.GetImageFromArray(values)
    volume.SetOrigin((10, 20, 30))
    volume.SetSpacing((0.4, 0.7, 1.8))
    volume.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    mask = sitk.GetImageFromArray(
        ((x - 20) ** 2 + (y - 16) ** 2 + (z - 12) ** 2 < 4).astype(np.uint8)
    )
    mask.CopyInformation(volume)
    block = tool(
        "volume_blobs",
        method=method,
        sigma_mode="per_axis",
        min_sigma_axes=[1, 1.1, 1.2],
        max_sigma_axes=[5, 4.8, 4.5],
        threshold=0.13,
    )
    options = {"num_sigma": 10} if method == "blob_log" else {"sigma_ratio": 1.6}
    expected = getattr(feature, method)(
        values,
        min_sigma=(1.2, 1.1, 1),
        max_sigma=(4.5, 4.8, 5),
        threshold=0.13,
        **options,
    )
    assert len(expected) == 1
    result = block.execute({"image": MedicalImage(volume), "mask": MedicalImage(mask)})
    assert result is not None, block.error
    assert result.outputs["count"] == 1
    item = result.outputs["blobs"]["items"][0]
    np.testing.assert_allclose(item["center_xyz"], expected[0, [2, 1, 0]])
    np.testing.assert_allclose(item["physical_center"], [-1.2, 28, 51.6])
    np.testing.assert_allclose(
        item["physical_radius_xyz"], expected[0, [5, 4, 3]] * np.sqrt(3) * [0.4, 0.7, 1.8]
    )
    mask.SetOrigin((0, 0, 0))
    assert block.execute({"image": MedicalImage(volume), "mask": MedicalImage(mask)}) is None
    assert "share the image physical grid" in block.error


def test_scale_limits_and_rejection_are_contained():
    image = np.zeros((23, 28), dtype=np.uint8)
    doh = tool("blob_doh", min_sigma=1)
    assert doh.execute({"image": image}) is None
    assert "Min sigma" in doh.error
    dog = tool("blob_dog", min_sigma=0.5, max_sigma=64, sigma_ratio=1.05)
    assert dog.execute({"image": image}) is None
    assert "32 scales" in dog.error
    log = tool("blob_log", minimum_count=1)
    result = log.execute({"image": image})
    assert result is not None and not result.passed
    assert result.outputs["count"] == 0


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_disk_example(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        for name in ("log", "dog", "doh"):
            result = graph.blocks[name].last_result
            assert result.outputs["count"] == 3
            centers = result.outputs["points"]
            np.testing.assert_allclose(centers, [[35, 48], [148, 52], [93, 94]], atol=1)
            radii = [row["metrics"]["radius"] for row in result.outputs["collection"]["items"]]
            np.testing.assert_allclose(radii, [7, 20, 12], atol=1.3)
    finally:
        graph.close()


def test_saved_volume_example():
    pytest.importorskip("SimpleITK")
    graph = Graph.load(VOLUME_PROJECT, builtin_registry())
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        for name in ("log", "dog"):
            data = graph.blocks[name].last_result.outputs["blobs"]
            assert data["count"] == 1
            item = data["items"][0]
            assert item["center_xyz"] == [20, 16, 12]
            np.testing.assert_allclose(item["physical_center"], [-1.2, 28, 51.6])
    finally:
        graph.close()
