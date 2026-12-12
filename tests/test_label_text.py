"""Compare label identifiers and check the code-relative OCR geometry."""

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock


def test_code_crop_retains_source_coordinates_for_selected_barcode():
    registry = builtin_registry()
    locator = registry.create(
        "inspect.crop_code128_text",
        parameters={
            "target_prefix": "1Z",
            "relative_rect": [0.25, 1.1, 0.5, 0.4],
            "width": 80,
            "height": 16,
        },
    )
    clock = TicketClock()
    context = {"ticket": clock.issue("label"), "spatial": frame([140, 100], "camera")}
    image = np.indices((100, 140), dtype=np.uint8)[0]
    code = {
        "text": "1Z90P",
        "symbology": "Code128",
        "corners": [[20, 20], [80, 20], [80, 40], [20, 40]],
    }
    result = locator.execute({"image": ValuePacket(image, context), "codes": [code]})
    assert result.passed, locator.error
    assert result.outputs["image"].shape == (16, 80)
    assert result.outputs["image"][0, 0] == 42
    assert result.outputs["regions"]["image_size"] == [80, 16]
    assert result.outputs["selected"] == [code]
    assert result.payloads["selected"]["spatial"] == context["spatial"]
    assert result.payloads["regions"]["spatial"]["image_size"] == [80, 16]
    assert result.payloads["regions"]["spatial"]["root_id"] == "camera"
    np.testing.assert_allclose(result.outputs["geometry"]["output_to_input"][0][2], 35, atol=1e-5)


@pytest.mark.parametrize(
    ("codes", "rect", "reason"),
    [
        ([], [0.2, 1, 0.5, 0.3], "label_code_missing"),
        (["1Z", "1Z"], [0.2, 1, 0.5, 0.3], "label_code_ambiguous"),
        (["1Z"], [0.2, 4, 0.5, 0.3], "label_text_out_of_view"),
    ],
)
def test_unavailable_crop_emits_an_empty_ocr_region(codes, rect, reason):
    image = np.zeros((100, 140), np.uint8)
    records = [
        {"text": item, "symbology": "Code128", "corners": [[20, 20], [80, 20], [80, 45], [20, 45]]}
        for item in codes
    ]
    locator = builtin_registry().create(
        "inspect.crop_code128_text", parameters={"relative_rect": rect}
    )
    result = locator.execute({"image": image, "codes": records})
    assert not result.passed
    assert [r["code"] for r in result.fail_reasons] == [reason]
    assert result.outputs["regions"]["items"] == []
    assert result.outputs["geometry"] is NO_VALUE
    assert result.outputs["image"].shape == image.shape


@pytest.mark.parametrize(
    ("text", "expected", "mode", "reason"),
    [
        ("1Z 990P\n", ["1Z990P"], "ignore_ascii_whitespace", None),
        ("1z 990p", ["1Z990P"], "ignore_ascii_whitespace_and_case", None),
        ("1Z99OP", ["1Z990P"], "ignore_ascii_whitespace", "label_text_mismatch"),
        ("1Z-990P", ["1Z990P"], "ignore_ascii_whitespace", "label_text_mismatch"),
        ("1Z 990P", ["1Z990P"], "literal", "label_text_mismatch"),
        ("   ", ["1Z990P"], "ignore_ascii_whitespace", "label_print_missing"),
        ("1Z990P", [], "literal", "label_code_missing"),
        ("1Z990P", ["1Z990P", "1Z990P"], "literal", "label_code_ambiguous"),
    ],
)
def test_printed_id_comparison_requires_one_exact_meaningful_read(text, expected, mode, reason):
    verify = builtin_registry().create(
        "inspect.verify_printed_code", parameters={"normalization": mode}
    )
    result = verify.execute({"text": text, "codes": [{"text": value} for value in expected]})
    assert result.passed is (reason is None)
    assert result.outputs["matched"] is result.passed
    assert [row["code"] for row in result.fail_reasons] == ([] if reason is None else [reason])


def test_comparison_accepts_crop_grid_and_rejects_a_stale_ticket():
    verify = builtin_registry().create("inspect.verify_printed_code")
    clock = TicketClock()
    ticket = clock.issue("camera")
    crop = {"ticket": ticket, "spatial": frame([760, 72], "crop")}
    camera = {"ticket": ticket, "spatial": frame([1500, 2000], "camera")}
    code = [{"text": "1Z990P"}]
    result = verify.execute(
        {"text": ValuePacket("1Z990P", crop), "codes": ValuePacket(code, camera)}
    )
    assert result.passed
    camera["ticket"] = clock.issue("camera")
    assert (
        verify.execute({"text": ValuePacket("1Z990P", crop), "codes": ValuePacket(code, camera)})
        is None
    )
    assert "same image ticket" in verify.error
