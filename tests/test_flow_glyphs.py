"""Check masks, displacement conventions, graphics and grid validation."""

import numpy as np

from opencv_dataflow.flow_glyphs import DrawDenseFlow
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.sequence_tools import DenseFlow


def test_arrows_keep_signed_lengths_and_skip_invalid_or_unsupported_origins():
    image = np.full((24, 24), 40, np.uint8)
    vectors = np.zeros((24, 24, 2), np.float32)
    vectors[4, 4] = (2, 1)
    vectors[4, 12] = (np.nan, 0)
    vectors[4, 20] = (0, 2)
    vectors[12, 4] = (-2, 1)
    vectors[12, 12] = (6, 8)
    vectors[20, 20] = (0.1, 0)
    mask = np.full(image.shape, 255, np.uint8)
    mask[4, 20] = 0
    block = DrawDenseFlow(parameters={"step": 8, "scale": 2.0, "maximum_motion": 8})
    block.exposed_outputs.append("result_graphics")
    grid = {"spatial": frame((24, 24), "camera")}
    result = block.execute({"image": ValuePacket(image, grid), "flow": DenseFlow(vectors), "mask": mask})
    assert result and result.passed, block.error
    assert result.outputs["report"] == {"eligible_vectors": 2, "drawn_vectors": 2, "step": 8}
    (layer,) = result.outputs["result_graphics"].layers
    assert layer.payload["spatial"] == grid["spatial"]
    first, second = layer.objects
    assert first.kind == "arrow" and first.points == ((4.0, 4.0), (8.0, 6.0))
    assert second.points == ((4.0, 12.0), (0.0, 14.0)) and first.color != second.color
    overlay = result.outputs["overlay"]
    assert overlay.shape == (24, 24, 3)
    assert np.any(overlay[4, 4] != 40) and np.all(overlay[4, 20] == 40)
    assert vectors[12, 12].tolist() == [6, 8] and np.isnan(vectors[4, 12, 0])


def test_bounds_dense_field_and_uses_deterministic_cap():
    block = DrawDenseFlow(parameters={"step": 8, "max_vectors": 2, "style": "line"})
    image = np.zeros((24, 24), np.uint8)
    flow = np.ones((*image.shape, 2), np.float32)
    result = block.execute({"image": image, "flow": flow})
    assert result.outputs["report"]["eligible_vectors"] == 9
    objects = result.drawings["Dense motion vectors"].objects
    assert [item.points[0] for item in objects] == [(4.0, 4.0), (20.0, 20.0)]
    assert all(item.kind == "polyline" for item in objects)
    other = ValuePacket(flow, {"spatial": frame((24, 24), "other")})
    source = ValuePacket(image, {"spatial": frame((24, 24), "source")})
    assert block.execute({"image": source, "flow": other}) is None
    assert "coordinate frame differs" in block.error
