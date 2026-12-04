"""Inclusive mask cleanup, sparse IDs, selection, and example replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame

morphology = pytest.importorskip("skimage.morphology")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/size_cleanup/size_cleanup.json"
)


def block(name, **parameters):
    return builtin_registry().create(f"skimage.remove_small_{name}", parameters=parameters)


@pytest.mark.parametrize("connectivity,rank", [("4", 1), ("8", 2)])
def test_binary_operations_match_native_inclusive_threshold(connectivity, rank):
    mask = np.zeros((10, 14), bool)
    mask[0:2, 0:2] = True
    mask[2:4, 2:4] = True
    mask[7:9, 7:10] = True
    objects = block("objects", max_size=4, connectivity=connectivity)
    result = objects.execute({"image": mask})
    assert result is not None, objects.error
    expected = morphology.remove_small_objects(mask, max_size=4, connectivity=rank)
    np.testing.assert_array_equal(result.outputs["mask"] != 0, expected)
    np.testing.assert_array_equal(result.outputs["removed"] != 0, mask & ~expected)
    assert result.outputs["labels"] is NO_VALUE

    holes = block("holes", max_size=4, connectivity=connectivity, border_policy="include_border")
    source = (~mask).astype(np.uint8) * 255
    result = holes.execute({"image": source})
    assert result is not None, holes.error
    expected = morphology.remove_small_holes(~mask, max_size=4, connectivity=rank)
    np.testing.assert_array_equal(result.outputs["mask"] != 0, expected)
    np.testing.assert_array_equal(result.outputs["filled"] != 0, expected & mask)


@pytest.mark.parametrize("background", [0, -1])
def test_sparse_label_ids_are_preserved_and_grouped_across_gaps(background):
    source = np.full((8, 12), background, np.int32)
    source[0, 0] = source[0, 11] = source[7, 0] = source[7, 11] = 2**31 - 1
    keep = -30 if background == 0 else 0
    source[1, 4:8] = source[4, 4] = keep
    if background == 0:
        source[6, 9:11] = -1
    tool = block("objects", input_mode="labels", background_label=background, max_size=4)
    result = tool.execute({"image": source})
    assert result is not None, tool.error
    expected = source.copy()
    expected[source == 2**31 - 1] = background
    np.testing.assert_array_equal(result.outputs["labels"], expected)
    np.testing.assert_array_equal(result.outputs["mask"] != 0, expected == keep)
    assert result.outputs["info"] == {"foreground_pixels": 5, "changed_pixels": 4}


def test_labeled_holes_convert_to_binary_and_protect_void_in_enclosed_mode():
    labels = np.full((9, 11), -20, np.int16)
    labels[0, 1:3] = 31
    labels[2, 2:4] = 31
    labels[5, 7:9] = 31
    labels[5, 9] = -1
    expected = (labels != 31) & (labels != -1)
    expected[2, 2:4] = True
    tool = block("holes", input_mode="labels", background_label=31, max_size=3, connectivity="4")
    result = tool.execute({"image": labels})
    assert result is not None, tool.error
    np.testing.assert_array_equal(result.outputs["mask"] != 0, expected)
    assert result.outputs["info"]["changed_pixels"] == 2
    assert result.outputs["mask"].dtype == np.uint8
    assert labels[2, 2] == 31


@pytest.mark.parametrize("name", ["objects", "holes"])
def test_selection_limits_edits_but_size_uses_full_image(name):
    components = np.zeros((13, 16), np.uint8)
    components[2:4, 3:6] = 255
    components[8:10, 10:12] = 255
    selection = np.zeros_like(components)
    selection[2:4, 5] = 255
    selection[8:10, 11] = 255
    source = components if name == "objects" else 255 - components
    changes = np.zeros_like(components)
    changes[8:10, 11] = 255
    tool = block(name, max_size=4)
    spatial = frame([16, 13], "source")
    result = tool.execute(
        {
            "image": ValuePacket(source, {"spatial": spatial}),
            "mask": ValuePacket(selection, {"spatial": spatial}),
        }
    )
    assert result is not None, tool.error
    output_name = "removed" if name == "objects" else "filled"
    np.testing.assert_array_equal(result.outputs[output_name], changes)
    np.testing.assert_array_equal(result.outputs["mask"], source ^ changes)
    assert result.payloads["mask"]["spatial"] == spatial
    foreign = ValuePacket(selection, {"spatial": frame([16, 13], "other")})
    assert (
        tool.execute({"image": ValuePacket(source, {"spatial": spatial}), "mask": foreign}) is None
    )
    assert "coordinate frame" in tool.error


@pytest.mark.parametrize("name", ["objects", "holes"])
def test_zero_cutoff_and_invalid_image_layout(name):
    tool = block(name, max_size=0)
    image = np.eye(4, 5, dtype=np.uint8) * 255
    result = tool.execute({"image": image})
    assert result is not None, tool.error
    np.testing.assert_array_equal(result.outputs["mask"], image)
    assert result.outputs["info"]["changed_pixels"] == 0
    assert tool.execute({"image": np.dstack((image, image, image))}) is None
    assert "single-channel" in tool.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_replays_both_connectivity_choices(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        source = graph.blocks["plate"].last_result.outputs["image"]
        for connectivity, count in (("4", 12), ("8", 4)):
            objects = graph.blocks[f"objects_{connectivity}"].last_result
            holes = graph.blocks[f"holes_{connectivity}"].last_result
            assert objects.outputs["info"]["changed_pixels"] == count
            assert holes.outputs["info"]["changed_pixels"] == count
            expected = source.copy()
            expected[5:7, 9:11] = 0
            expected[30:32, 30:32] = 255
            if connectivity == "4":
                expected[5:7, 31:33] = expected[7:9, 33:35] = 0
                expected[42:44, 50:52] = expected[44:46, 52:54] = 255
            np.testing.assert_array_equal(holes.outputs["mask"], expected)
            assert bool(objects.drawings) == bool(holes.drawings) == (profile == "debug")
    finally:
        graph.close()
