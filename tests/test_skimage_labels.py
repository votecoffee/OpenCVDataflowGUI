"""Check sparse label maps, border component policy, and the saved cleanup graph."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock, ticket_key
from opencv_dataflow.toolbox import block_entry

segmentation = pytest.importorskip("skimage.segmentation")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "skimage tools"
    / "label_cleanup"
    / "label_cleanup.json"
)


def tool(name, **parameters):
    return builtin_registry().create("skimage." + name, parameters=parameters)


def test_native_relabel_parity_and_roundtrip_for_high_ids():
    labels = np.array([[0, 2, 10], [2**31 - 1, 10, 0]], dtype=np.int32)
    expected, _, _ = segmentation.relabel_sequential(labels, offset=10)
    block = tool("relabel_sequential", offset=10)
    result = block.execute({"labels": labels})
    assert result is not None, block.error
    output = result.outputs["labels"]
    assert output.dtype == np.int32
    np.testing.assert_array_equal(output, expected)
    assert result.outputs["forward_map"] == [[0, 0], [2, 10], [10, 11], [2**31 - 1, 12]]
    inverse = dict(result.outputs["inverse_map"])
    np.testing.assert_array_equal(np.vectorize(inverse.__getitem__)(output), labels)
    assert block_entry(block).path == ("scikit-image", "Segmentation")


def test_relabel_preserves_exclusions_and_accepts_zero_as_a_class():
    labels = np.array([[-1, 0, 5, -(2**31)]], dtype=np.int32)
    ordinary = tool("relabel_sequential").execute({"labels": labels})
    np.testing.assert_array_equal(ordinary.outputs["labels"], [[-1, 0, 2, 1]])
    assert ordinary.outputs["forward_map"] == [[-(2**31), 1], [-1, -1], [0, 0], [5, 2]]
    zero_class = tool("relabel_sequential", background_label=-1)
    result = zero_class.execute({"labels": labels})
    assert result is not None, zero_class.error
    np.testing.assert_array_equal(result.outputs["labels"], [[0, 2, 3, 1]])
    assert result.outputs["inverse_map"] == [[0, -1], [1, -(2**31)], [2, 0], [3, 5]]


def test_relabel_passes_background_only_and_checks_offset_overflow():
    background = np.full((3, 4), -1, dtype=np.int16)
    assert tool("relabel_sequential").execute({"labels": background}).outputs["forward_map"] == [
        [-1, -1]
    ]
    block = tool("relabel_sequential", offset=2**31 - 1)
    single = block.execute({"labels": np.array([[0, 10]], dtype=np.uint8)})
    assert single is not None, block.error
    np.testing.assert_array_equal(single.outputs["labels"], [[0, 2**31 - 1]])
    assert block.execute({"labels": np.array([[0, 10, 20]], dtype=np.uint8)}) is None
    assert "int32 range" in block.error


def test_border_native_parity_for_disconnected_components_sharing_an_id():
    labels = np.zeros((15, 18), np.uint16)
    labels[1:4, 0:3] = 60000
    labels[5:9, 9:15] = 60000
    labels[12:14, 4:8] = 500
    original = labels.copy()
    block = tool("clear_border", buffer_size=1)
    result = block.execute({"labels": labels})
    assert result is not None, block.error
    expected = segmentation.clear_border(labels, buffer_size=1)
    np.testing.assert_array_equal(result.outputs["labels"], expected)
    np.testing.assert_array_equal(result.outputs["removed_mask"], (labels != expected) * 255)
    np.testing.assert_array_equal(labels, original)
    assert result.outputs["removed_labels"] == [
        {"label": 500, "removed_pixels": 8, "remaining_pixels": 0},
        {"label": 60000, "removed_pixels": 9, "remaining_pixels": 24},
    ]


def test_border_mask_scope_preserves_background_exclusions_and_ticket():
    labels = np.full((11, 14), -10, dtype=np.int32)
    labels[:2, 2:4] = 0
    labels[4:7, 5:8] = 44
    labels[9:10, 7:10] = -1
    valid = np.full(labels.shape, 255, np.uint8)
    valid[5, 6] = 0
    spatial = frame([14, 11], "camera")
    ticket = TicketClock().issue("camera")
    block = tool("clear_border", background_label=-10, fill_value=-1, buffer_size=12)
    result = block.execute(
        {
            "labels": ValuePacket(labels, {"spatial": spatial, "ticket": ticket}),
            "mask": ValuePacket(valid, {"spatial": spatial}),
        }
    )
    assert result is not None, block.error
    np.testing.assert_array_equal(result.outputs["labels"], np.where(labels == 44, -1, labels))
    np.testing.assert_array_equal(result.outputs["removed_mask"], (labels == 44) * 255)
    assert result.outputs["removed_labels"] == [
        {"label": 44, "removed_pixels": 9, "remaining_pixels": 0}
    ]
    for name in ("labels", "removed_mask"):
        assert result.payloads[name]["spatial"] == spatial
        assert ticket_key(result.payloads[name]["ticket"]) == ticket_key(ticket)


def test_border_region_and_mask_frame_validation():
    labels = np.zeros((10, 12), np.uint8)
    labels[3:5, 1:4] = 3
    labels[5:7, 7:10] = 5
    spatial = frame([12, 10], "image")
    region = {
        "model": "image_region_v1",
        "image_size": [12, 10],
        "shape": "rectangle",
        "rectangle": [2, 2, 9, 6],
        "coordinate_context": spatial,
    }
    image = ValuePacket(labels, {"spatial": spatial})
    mask = ValuePacket(np.full(labels.shape, 255, np.uint8), {"spatial": frame([12, 10], "mask")})
    strict = tool("clear_border")
    assert strict.execute({"labels": image, "mask": mask}) is None
    assert "frame differs" in strict.error
    aligned = tool("clear_border", mask_alignment="pixel_grid")
    result = aligned.execute({"labels": image, "mask": mask, "region": region})
    assert result is not None, aligned.error
    np.testing.assert_array_equal(result.outputs["labels"], np.where(labels == 3, 0, labels))


@pytest.mark.parametrize("name", ["relabel_sequential", "clear_border"])
def test_large_id_count_is_rejected_before_native_mapping(name, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Excess label counts reached a native operation")

    monkeypatch.setattr(segmentation, name, unexpected)
    labels = np.arange(101**2, dtype=np.int32).reshape(101, 101)
    block = tool(name)
    assert block.execute({"labels": labels}) is None
    assert "10,000 foreground IDs" in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_public_cleanup_retains_interior_objects_and_reports_border_components(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        assert graph.blocks["compact"].last_result.outputs["forward_map"] == [
            [0, 0],
            [10, 1],
            [900, 2],
            [60000, 3],
        ]
        cleared = graph.blocks["clear"].last_result.outputs
        assert cleared["removed_labels"] == [
            {"label": 1, "removed_pixels": 128, "remaining_pixels": 0},
            {"label": 3, "removed_pixels": 16, "remaining_pixels": 184},
        ]
        assert np.count_nonzero(cleared["removed_mask"]) == 144
        items = graph.blocks["measure"].last_result.outputs["collection"]["items"]
        assert [(item["id"], item["metrics"]["area"]) for item in items] == [(2, 192), (3, 184)]
    finally:
        graph.close()
