"""Native component-tree parity, bounded reuse, and grayscale filter graph replay."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import ValuePacket, describe_value, frame, packet_for
from opencv_dataflow.tickets import TicketClock

morphology = pytest.importorskip("skimage.morphology")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/area_opening/area_opening.json"
)
ATTRIBUTE_PROJECT = (
    PROJECT.parent.parent / "component_attribute_filters/component_attribute_filters.json"
)


def block(kind, **parameters):
    return builtin_registry().create(f"skimage.{kind}", parameters=parameters)


def fixture():
    samples = np.full((16, 23), -1000, np.int16)
    samples[2:13, 2:19] = 300
    samples[4:6, 4:6] = 1700
    samples[6:8, 6:8] = 1700
    samples[9:12, 12:16] = 2000
    return samples


@pytest.mark.parametrize("polarity", ["bright", "dark"])
def test_tree_matches_native_parent_and_traversal_and_is_immutable(polarity):
    from skimage.util import invert

    source = fixture()[:, ::-1]
    tool = block("max_tree", connectivity="8", polarity=polarity)
    result = tool.execute({"image": source})
    assert result is not None, tool.error
    tree = result.outputs["tree"]
    expected = source if polarity == "bright" else invert(source)
    parent, traversal = morphology.max_tree(expected, connectivity=2)
    np.testing.assert_array_equal(tree.parent, parent)
    np.testing.assert_array_equal(tree.traversal, traversal)
    np.testing.assert_array_equal(result.outputs["parent"], parent)
    assert result.outputs["parent"].dtype == np.int32
    assert deepcopy(tree) is tree
    for array in (tree.parent, tree.traversal):
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.flags.writeable = True
    description = describe_value(tree)
    assert description["image_size"] == [23, 16]
    assert description["root_index"] == int(traversal[0])


def test_invalid_traversal_or_parent_is_rejected_before_native_reuse():
    tool = block("max_tree")
    result = tool.execute({"image": fixture()})
    assert result is not None, tool.error
    tree = result.outputs["tree"]
    bad_order = tree.traversal.copy()
    bad_order[0] = bad_order[1]
    with pytest.raises(ValidationError, match="exactly once"):
        replace(tree, _traversal_bytes=bad_order.tobytes())
    bad_parent = tree.parent.copy().ravel()
    bad_parent[tree.traversal[1]] = -1
    with pytest.raises(ValidationError, match="outside"):
        replace(tree, _parent_bytes=bad_parent.tobytes())
    bad_parent[tree.traversal[1]] = tree.traversal[-1]
    with pytest.raises(ValidationError, match="parent before its child"):
        replace(tree, _parent_bytes=bad_parent.tobytes())
    with pytest.raises(ValidationError, match="buffers"):
        replace(tree, _parent_bytes=b"")


def test_area_opening_reuses_shared_tree_in_parallel(monkeypatch):
    source = fixture()
    original_tree = block("max_tree", connectivity="8")
    result = original_tree.execute({"image": source})
    assert result is not None, original_tree.error
    tree = result.outputs["tree"]
    cutoffs = (1, 5, 8, 9, 12, 13)
    native = [morphology.area_opening(source, value, connectivity=2) for value in cutoffs]
    tools = [block("area_opening", area_threshold=value, connectivity="8") for value in cutoffs]

    def forbidden(*args, **kwargs):
        raise AssertionError("Area opening rebuilt the supplied component tree")

    # The implementation resolves max_tree in the underlying public function's globals.
    monkeypatch.setitem(morphology.area_opening.__globals__, "max_tree", forbidden)

    def run(tool):
        return tool.execute({"image": source, "tree": tree})

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(run, tools))
    for configured, result, expected in zip(tools, results, native, strict=True):
        assert result is not None, configured.error
        np.testing.assert_array_equal(result.outputs["image"], expected)
        np.testing.assert_array_equal(result.outputs["changed"] != 0, expected != source)
        assert result.outputs["image"].dtype == source.dtype
        assert result.outputs["info"]["tree_reused"]


def test_guard_rejects_stale_pixels_dtype_polarity_topology_and_coordinate_frames():
    source = fixture()
    root = frame([23, 16], "shared")
    ticket = TicketClock().issue("camera")
    payload = {"spatial": root, "ticket": ticket}
    image = ValuePacket(source, payload)
    builder = block("max_tree")
    result = builder.execute({"image": image})
    assert result is not None, builder.error
    tree = packet_for(result, "tree")
    opening = block("area_opening")
    changed = source.copy()
    changed[0, 0] += 1
    for alternate in (changed, source.astype(np.int32), source[:, :-1]):
        assert opening.execute({"image": alternate, "tree": tree}) is None
        assert "same source pixels and dtype" in opening.error
    wrong_frame = ValuePacket(source, {"spatial": frame([23, 16], "other")})
    assert opening.execute({"image": wrong_frame, "tree": tree}) is None
    assert "different image coordinate frame" in opening.error
    topology = block("area_opening", connectivity="8")
    assert topology.execute({"image": image, "tree": tree}) is None
    assert "connectivity" in topology.error
    dark = block("max_tree", polarity="dark").execute({"image": source}).outputs["tree"]
    assert opening.execute({"image": source, "tree": dark}) is None
    assert "bright component tree" in opening.error
    assert opening.execute({"image": source, "tree": {"model": "skimage_max_tree_v1"}}) is None
    assert "Connect a tree" in opening.error


def test_unwired_area_opening_clips_only_writes_and_accepts_readonly_data():
    data = fixture().astype(np.float32) * 0.001 - 0.75
    source = np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)
    mask = np.zeros(data.shape, dtype=np.uint8)
    mask[4, 4:6] = 255
    mask[9, 12:14] = 255
    tool = block("area_opening", area_threshold=5)
    result = tool.execute({"image": source, "mask": mask})
    assert result is not None, tool.error
    expected = np.where(mask != 0, morphology.area_opening(data, 5), data)
    np.testing.assert_array_equal(result.outputs["image"], expected)
    assert result.outputs["info"] == {"changed_pixels": 2, "tree_reused": False}
    invalid = block("max_tree")
    assert invalid.execute({"image": source[:2]}) is None
    assert "axes of 3" in invalid.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_graph_builds_one_tree_and_keeps_exact_threshold(profile, monkeypatch):
    native = morphology.max_tree
    calls = []

    def observed(*args, **kwargs):
        calls.append(1)
        return native(*args, **kwargs)

    monkeypatch.setattr(morphology, "max_tree", observed)
    monkeypatch.setitem(morphology.area_opening.__globals__, "max_tree", observed)
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        assert len(calls) == 1
        source = graph.blocks["panel"].last_result.outputs["image"]
        for key, count in (("opening_12", 6), ("opening_21", 38)):
            result = graph.blocks[key].last_result
            expected = source.copy()
            expected[25:27, 25:28] = 19400
            if key == "opening_21":
                expected[32:35, 40:44] = expected[47:48, 55:75] = 19400
            np.testing.assert_array_equal(result.outputs["image"], expected)
            assert result.outputs["info"] == {"changed_pixels": count, "tree_reused": True}
    finally:
        graph.close()


@pytest.mark.parametrize(
    ("kind", "parameter", "value", "polarity"),
    [
        ("area_closing", "area_threshold", 7, "dark"),
        ("diameter_opening", "diameter_threshold", 5, "bright"),
        ("diameter_closing", "diameter_threshold", 5, "dark"),
    ],
)
def test_component_filters_match_native_inside_mask(kind, parameter, value, polarity):
    source = np.asfortranarray(fixture().astype(np.float32) / 256)
    source[9, 5:7] = source[8, 16:18] = -2
    source.setflags(write=False)
    mask = np.zeros(source.shape, dtype=np.uint8)
    mask[:, 3:16] = 255
    connectivity = "8"
    options = {parameter: value}
    native = getattr(morphology, kind)
    full = native(source.copy(), connectivity=2, **options)
    expected = np.where(mask, full, source)
    if polarity == "dark":
        assert np.any((full != source) & (mask == 0))
    comparison = np.greater_equal if polarity == "dark" else np.less_equal
    assert comparison(expected, source).all()
    changed = (expected != source).astype(np.uint8) * 255
    assert np.any(changed)
    tree = block("max_tree", polarity=polarity, connectivity=connectivity)
    built = tree.execute({"image": source})
    assert built is not None, tree.error
    tool = block(kind, connectivity=connectivity, **options)
    for packet in ({}, {"tree": packet_for(built, "tree")}):
        result = tool.execute({"image": source, "mask": mask, **packet})
        assert result is not None, tool.error
        assert result.outputs["image"].dtype == source.dtype
        np.testing.assert_array_equal(result.outputs["image"], expected)
        np.testing.assert_array_equal(result.outputs["changed"], changed)
        assert result.outputs["info"] == {
            "changed_pixels": np.count_nonzero(changed),
            "tree_reused": bool(packet),
        }


def test_closings_reject_bright_trees():
    source = fixture()
    tree = block("max_tree").execute({"image": source}).outputs["tree"]
    for kind in ("area_closing", "diameter_closing"):
        tool = block(kind)
        assert tool.execute({"image": source, "tree": tree}) is None
        assert "requires a dark component tree" in tool.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_attribute_graph_matches_panel_geometry(profile, monkeypatch):
    native = morphology.max_tree
    calls = []

    def observed(*args, **kwargs):
        calls.append(1)
        return native(*args, **kwargs)

    monkeypatch.setattr(morphology, "max_tree", observed)
    monkeypatch.setitem(morphology.area_closing.__globals__, "max_tree", observed)
    graph = Graph.load(ATTRIBUTE_PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        assert len(calls) == 2
        source = graph.blocks["panel"].last_result.outputs["image"]
        for kind, top, count in (
            ("area_closing", 15, 48),
            ("diameter_closing", 15, 22),
            ("diameter_opening", 47, 22),
        ):
            result = graph.blocks[kind].last_result
            expected = source.copy()
            expected[top : top + 2, 15:18] = expected[top : top + 4, 35:39] = 23000
            if kind == "area_closing":
                expected[top, 54:72] = expected[top, 86:94] = 23000
            np.testing.assert_array_equal(result.outputs["image"], expected)
            assert result.outputs["info"] == {"changed_pixels": count, "tree_reused": True}
    finally:
        graph.close()
