"""Verify reference-patch correction, pixel validity and the photographed replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.reference_patch_balance import ReferencePatchColorBalance

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/applications/pcb_color_inspection"


def integer_image():
    image = np.zeros((12, 20, 4), dtype=np.uint16)
    image[..., :3] = [10_000, 20_000, 25_000]
    image[..., 3] = 32_000
    return ImageArray(image, "rgba")


def anchor_tool():
    return ReferencePatchColorBalance(parameters={
        "transfer": "linear",
        "patches": [
            {"name": "first", "rectangle": [0, 0, 6, 6],
             "linear_rgb": (np.array([20_000, 10_000, 37_500]) / 65535).tolist()},
            {"name": "second", "rectangle": [8, 0, 6, 6],
             "linear_rgb": (np.array([20_000, 10_000, 37_500]) / 65535).tolist()},
        ],
    })


def test_gain_restores_color_without_revalidating_original_clipping_or_overflow():
    source = integer_image()
    source[9, 0, 1] = 65535
    source[9, 1, 0] = 40_000
    source[9, 2, 3] = 0
    before = source.copy()
    block = anchor_tool()
    result = block.execute({"image": source})
    assert result is not None and result.passed, block.error
    output, valid = result.outputs["image"], result.outputs["valid_mask"]
    assert output.dtype == np.uint16 and image_format(output) == "rgba"
    assert result.outputs["report"]["applied_gain_rgb"] == pytest.approx([2, 0.5, 1.5])
    np.testing.assert_array_equal(output[7, 7], [20_000, 10_000, 37_500, 32_000])
    assert output[9, 0, 1] < 65535
    assert output[9, 1, 0] == 65535
    assert valid[9, :4].tolist() == [0, 0, 0, 255]
    np.testing.assert_array_equal(output[..., 3], source[..., 3])
    np.testing.assert_array_equal(source, before)


def test_disagreement_and_insufficient_reference_coverage_withhold_outputs():
    image = integer_image()
    block = anchor_tool()
    assert block.execute({"image": image}).passed
    image[:6, :6, :3] = [6_500, 13_000, 16_250]
    failure = block.execute({"image": image})
    assert not failure.passed
    assert {reason["code"] for reason in failure.fail_reasons} == {"color_anchor_disagreement"}
    assert failure.outputs["image"] is NO_VALUE and failure.outputs["valid_mask"] is NO_VALUE
    image[:6, :6, :3] = [10_000, 20_000, 25_000]
    selection = np.full(image.shape[:2], 255, np.uint8)
    selection[:3, :6] = 0
    held = block.execute({"image": image, "mask": selection})
    assert not held.passed
    assert held.outputs["report"]["patches"][0]["usable_fraction"] == 0.5
    assert [reason["code"] for reason in held.fail_reasons] == ["color_anchor_coverage"]
    assert held.outputs["image"] is NO_VALUE


@pytest.mark.local_examples
def test_saved_color_balance_cases_keep_illumination_and_material_failures_separate(tmp_path):
    for name, expected in (
        ("reference_patch_balance.json",
         (None, "color_zone_delta_e", "color_zone_insufficient_pixels")),
        ("reference_patch_holds.json", ("color_anchor_coverage", "color_anchor_disagreement")),
    ):
        saved = tmp_path / name
        with ProjectSession.open(EXAMPLE / name) as session:
            session.save(saved)
        with ProjectSession.open(saved) as session:
            graph = session.graph
            assert validate_graph(graph)["valid"]
            for reason in expected:
                graph.run()
                judged = graph.blocks["judge"].last_result
                assert judged is not None
                assert judged.passed is (reason is None)
                assert reason is None or reason in {item["code"] for item in judged.fail_reasons}
                anchor = graph.blocks["balance"].last_result
                if reason and reason.startswith("color_anchor"):
                    assert anchor.outputs["image"] is NO_VALUE
                else:
                    assert anchor.passed
                    assert anchor.outputs["report"]["applied_gain_rgb"] is not None
                assert graph.blocks["review"].last_result is not None
