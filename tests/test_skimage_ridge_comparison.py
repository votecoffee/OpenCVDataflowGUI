"""Native ridge responses, selection, spatial metadata, and saved panel replay."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

filters = pytest.importorskip("skimage.filters")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/ridge_comparison/ridge_comparison.json"
)


@pytest.mark.parametrize("polarity", ["dark", "bright"])
@pytest.mark.parametrize(
    ("kind", "parameters", "native"),
    [
        ("frangi", {"gamma_mode": "auto", "beta": 0.7}, {"gamma": None, "beta": 0.7}),
        ("meijering", {"alpha_mode": "fixed", "alpha": 0.18}, {"alpha": 0.18}),
        ("hessian", {"gamma_mode": "fixed", "gamma": 810}, {"gamma": 810}),
    ],
)
def test_native_parity_on_color_with_mask_and_constant_border(kind, parameters, native, polarity):
    rng = np.random.default_rng(88)
    bgr = rng.integers(3000, 30000, (29, 37, 3), dtype=np.uint16)
    source = ImageArray(bgr[..., ::-1].copy(), "rgb")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    ticket = TicketClock().issue("panel")
    spatial = frame([37, 29], "fixture")
    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[0:21, 0:32] = 255
    region = {"shape": "rectangle", "rectangle": [0, 3, 30, 26], "image_size": [37, 29]}
    region["model"] = "image_region_v1"
    sigmas = [4, 1, 2.5]
    dark = polarity == "dark"
    reference = getattr(filters, kind)(
        gray,
        sigmas=sigmas,
        black_ridges=dark,
        mode="constant",
        cval=4100 if dark else -4100,
        **native,
    )
    expected = np.zeros(gray.shape, dtype=np.float32)
    expected[3:21, 0:30] = reference[3:21, 0:30]
    block = builtin_registry().create(
        f"skimage.{kind}",
        parameters={
            "sigmas": sigmas,
            "polarity": polarity,
            "border": "constant",
            "border_value": 4100,
            **parameters,
        },
    )
    result = block.execute(
        {
            "image": ValuePacket(source, {"ticket": ticket, "spatial": spatial}),
            "mask": mask,
            "region": region,
        }
    )
    assert result is not None, block.error
    np.testing.assert_array_equal(result.outputs["image"], expected)
    assert result.payloads["image"]["spatial"] == spatial
    assert result.payloads["image"]["ticket"] == ticket
    assert block_entry(block).path == ("scikit-image", "Filtering")


def test_hybrid_hessian_keeps_the_native_zero_response_convention():
    registry = builtin_registry()
    source = np.zeros((31, 41), dtype=np.int16)
    for name, expected in (("frangi", 0), ("meijering", 0), ("hessian", 1)):
        block = registry.create(f"skimage.{name}")
        result = block.execute({"image": source})
        assert result is not None, block.error
        assert np.all(result.outputs["image"] == expected)
    for name in ("area_opening", "diameter_closing"):
        assert block_entry(registry.create(f"skimage.{name}")).path == (
            "scikit-image",
            "Morphology",
        )


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_panel_graph_distinguishes_ridges_and_reports_sato_scale(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        for name in ("frangi", "meijering", "sato"):
            response = graph.blocks[name].last_result.outputs["image"]
            assert min(response[58, [32, 82]]) > max(response[58, [8, 134, 173]])
        np.testing.assert_array_equal(
            graph.blocks["sato"].last_result.outputs["scale"][58, [32, 82]], [1, 4]
        )
    finally:
        graph.close()
