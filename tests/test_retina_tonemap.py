"""Validate the single-frame Retina path against native output and known marks."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.native_runtime import cpu_execution
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

EXAMPLE = Path(__file__).parents[1] / "examples/opencv tools/retina_tonemap"
TYPE = "cv.tonemap_retina"


def native(samples, *, photo=0.75, ganglion=0.75, mosaic="BAYER"):
    height, width = samples.shape[:2]
    color = samples.ndim == 3
    with cpu_execution():
        mapper = cv2.bioinspired.Retina_create(
            (width, height), color, getattr(cv2.bioinspired, "RETINA_COLOR_" + mosaic)
        )
    mapper.setupOPLandIPLParvoChannel(color, True, photo, 0.9, 0.53, 0.01, 0.5, 7.0, ganglion)
    return mapper.applyFastToneMapping(samples)


def crop(image, bounds):
    x, y, width, height = bounds
    return image[y : y + height, x : x + width].astype(float)


@pytest.mark.local_examples
def test_saved_plate_native_parity_contrast_and_negative_controls():
    graph = Graph.load(EXAMPLE / "retina_tonemap.json", builtin_registry())
    graph.set_branch_workers(2)
    try:
        graph.run()
        source = graph.blocks["source"].last_result.outputs["image"]
        before = graph.blocks["linear"].last_result.outputs["image"]
        block = graph.blocks["retina"]
        result = block.last_result
        assert result and result.passed, block.error
        after = result.outputs["image"]
        assert source.dtype == np.uint16
        assert after.dtype == np.uint8 and image_format(after) == "gray"
        expected = native((source.astype(float) / 257).astype(np.float32))
        np.testing.assert_array_equal(after, expected)
        assert result.outputs["report"]["input_white"] == 65535
        assert result.payloads["image"]["spatial"]["image_size"] == [320, 188]

        truth = json.loads((EXAMPLE / "assets/truth.json").read_bytes())
        contrasts = []
        for image in (before, after):
            contrasts.append(
                [
                    crop(image, background).mean() - crop(image, mark).mean()
                    for background, mark in zip(
                        truth["adjacent_background"], truth["marks"], strict=True
                    )
                ]
            )
            assert not np.any((image == 0) | (image == 255))
            for clean in truth["clean_windows"]:
                local = crop(image, clean)
                assert not np.any(np.abs(np.diff(local, axis=1)) >= 5)
                assert not np.any(np.abs(np.diff(local, axis=0)) >= 5)
        np.testing.assert_array_equal(contrasts, [[6, 80], [7, 49]])
    finally:
        graph.close()


def test_float_rgb_scaling_and_native_color_settings_are_stateless():
    registry = builtin_registry()
    block = registry.create(
        TYPE,
        parameters={
            "color_sampling": "diagonal",
            "photoreceptor_sensitivity": 0.59,
            "ganglion_sensitivity": 0.81,
        },
    )
    assert block_entry(block).path == (
        "OpenCV",
        "Bioinspired Vision (bioinspired)",
        "Exposure stacks",
    )
    rng = np.random.default_rng(1489)
    raw = rng.uniform(0.02, 15, (53, 65, 3))
    rgb = ImageArray(raw, "rgb")
    out = block.execute({"image": rgb})
    assert out and out.passed, block.error
    assert out.outputs["report"]["input_white"] == raw.max()
    assert image_format(out.outputs["image"]) == "rgb"
    signal = (raw[..., ::-1] * (255 / raw.max())).astype(np.float32)
    expected = native(signal, photo=0.59, ganglion=0.81, mosaic="DIAGONAL")[..., ::-1]
    np.testing.assert_array_equal(out.outputs["image"], expected)
    assert block.execute({"image": ImageArray(raw[:, ::-1], "rgb")}).passed
    repeat = block.execute({"image": rgb})
    np.testing.assert_array_equal(repeat.outputs["image"], expected)


def test_region_and_mask_limit_writes_and_keep_frame_and_ticket():
    registry = builtin_registry()
    block = registry.create(TYPE)
    y, x = np.indices((48, 64))
    image = (27 + x * 3 + y // 4).astype(np.uint8)
    spatial = frame([64, 48], "camera")
    ticket = TicketClock("retina").issue("camera", "fixed", "one")
    packet = ValuePacket(image, {"spatial": spatial, "ticket": ticket})
    region_block = registry.create("region.shape", parameters={"rectangle": [8, 9, 25, 24]})
    region = region_block.execute({"image": packet}).outputs["region"]
    mask = np.zeros_like(image)
    mask[20:, :45] = 255
    result = block.execute({"image": packet, "mask": mask, "region": region})
    assert result and result.passed, block.error
    selected = np.zeros_like(image, dtype=bool)
    selected[20:33, 8:33] = True
    assert result.outputs["report"]["selected_pixels"] == int(selected.sum())
    adapted = native(image.astype(np.float32))
    np.testing.assert_array_equal(result.outputs["image"][selected], adapted[selected])
    np.testing.assert_array_equal(result.outputs["image"][~selected], image[~selected])
    assert result.payloads["image"]["ticket"] == ticket
    assert result.payloads["image"]["spatial"] == spatial

    no_selection = block.execute({"image": packet, "mask": np.zeros_like(mask)})
    assert no_selection.outputs["report"]["selected_pixels"] == 0
    np.testing.assert_array_equal(no_selection.outputs["image"], image)

    black = block.execute({"image": np.zeros_like(image)})
    assert black and black.passed and not black.outputs["image"].any()
    mismatch = ValuePacket(mask, {"spatial": frame([64, 48], "other-camera")})
    assert block.execute({"image": packet, "mask": mismatch}) is None
    assert "coordinate frame differs" in block.error


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.full((16, 16), -0.1, np.float32), "nonnegative"),
        (np.full((16, 16), np.nan, np.float32), "finite"),
        (np.zeros((16, 16, 4), np.uint8), "matching pixel channels"),
        (np.zeros((15, 16), np.uint8), "16–4096 pixels"),
    ],
)
def test_invalid_inputs_are_diagnostic(image, message):
    block = builtin_registry().create(TYPE)
    assert block.execute({"image": image}) is None
    assert message in block.error
