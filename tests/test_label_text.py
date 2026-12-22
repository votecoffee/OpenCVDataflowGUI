"""Compare label identifiers and check the code-relative OCR geometry."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tesseract_ocr import _executable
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


@pytest.mark.parametrize("different_grid", [False, True])
def test_mismatch_review_reports_exact_spans_and_qualifies_word_geometry(different_grid):
    block = builtin_registry().create(
        "inspect.verify_printed_code", parameters={"diagnose_differences": True},
    )
    assert "words" not in block.exposed_inputs
    context = {"spatial": frame([100, 40], "rectified")}
    words_context = {"spatial": frame([100, 40], "unrelated")} if different_grid else context
    words = {
        "model": "tesseract_words_v1",
        "items": [
            {"text": "1Z", "bounds": [3, 2, 15, 9]},
            {"text": "OOP", "bounds": [27, 2, 19, 9]},
        ],
    }
    result = block.execute({
        "text": ValuePacket("1Z OOP", context),
        "codes": [{"text": "1Z00P"}],
        "words": ValuePacket(words, words_context),
    })
    assert result is not None and not result.passed, block.error
    review = result.outputs["report"]["review"]
    assert review["spans"] == [{
        "kind": "replace", "printed_span": [2, 4], "encoded_span": [2, 4],
        "printed_text": "OO", "encoded_text": "00",
    }]
    assert review["word_geometry_available"] is (not different_grid)
    if different_grid:
        assert review["word_boxes"] == [] and result.drawings == {}
    else:
        assert review["word_boxes"] == [{"word_index": 1, "text": "OOP", "bounds": [27, 2, 19, 9]}]
        layer = result.drawings["Disagreeing printed words"]
        assert layer.source == "words"
        assert layer.objects[0].points[0] == (27, 2)


def test_review_keeps_an_insertion_without_fabricating_an_ocr_box():
    block = builtin_registry().create(
        "inspect.verify_printed_code", parameters={"diagnose_differences": True},
    )
    context = {"spatial": frame([100, 40], "crop")}
    words = {"model": "tesseract_words_v1", "items": [{"text": "1ZAB", "bounds": [1, 2, 20, 9]}]}
    result = block.execute({
        "text": ValuePacket("1ZAB", context), "codes": [{"text": "1ZACB"}],
        "words": ValuePacket(words, context),
    })
    assert result is not None and not result.passed, block.error
    review = result.outputs["report"]["review"]
    assert review["spans"] == [{
        "kind": "insert", "printed_span": [3, 3], "encoded_span": [3, 4],
        "printed_text": "", "encoded_text": "C",
    }]
    assert review["word_geometry_available"] and review["word_boxes"] == []
    assert not result.drawings


def test_difference_limit_does_not_change_the_exact_match_contract():
    block = builtin_registry().create(
        "inspect.verify_printed_code", parameters={"diagnose_differences": True},
    )
    result = block.execute({"text": "0" * 513, "codes": [{"text": "0" * 512 + "1"}]})
    assert result is not None and not result.passed
    assert result.fail_reasons[0]["code"] == "label_text_mismatch"
    assert result.outputs["report"]["review"]["status"] == "text_too_long"


@pytest.mark.local_examples
def test_public_photographs_show_disagreeing_words_after_relocation_and_save_as(tmp_path):
    pytest.importorskip("zxingcpp")
    try:
        _executable()
    except ValidationError:
        pytest.skip("Tesseract executable unavailable")
    case = Path(__file__).resolve().parents[1] / "examples/applications/label_text_verification"
    relocated = tmp_path / "relocated"
    shutil.copytree(case, relocated)
    saved = tmp_path / "review.json"
    with ProjectSession.open(relocated / "mismatch_review.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        inner = graph.blocks["label_check"].graph
        # The last normal is the photographed OCR disagreement. The next frame edits one digit.
        for _ in range(3):
            graph.run()
            assert graph.blocks["judge"].last_result.final_judgment is True
        for printed, encoded, word in (("OO", "00", "OOP"), ("9", "4", "5359")):
            graph.run()
            compared = inner.blocks["compare"].last_result
            assert not compared.passed
            review = compared.outputs["report"]["review"]
            [span] = review["spans"]
            assert (span["printed_text"], span["encoded_text"]) == (printed, encoded)
            [box] = review["word_boxes"]
            assert box["text"] == word
            assert len(compared.drawings["Disagreeing printed words"].objects) == 1
            assert inner.blocks["overlay"].last_result.message.startswith("Overlaid 3 layers")
            assert graph.blocks["judge"].last_result.final_judgment is False
        assert [row["state"] for row in graph.filmstrip.snapshot()] == [
            "pass", "pass", "pass", "fail", "fail",
        ]


def test_word_confidence_distinguishes_an_exact_read_from_weak_evidence():
    tool = builtin_registry().create("inspect.verify_printed_code", parameters={
        "minimum_word_confidence": 0.85,
        "diagnose_differences": True,
    })
    crop = {"spatial": frame([100, 40], "crop")}
    inputs = {"text": ValuePacket("1Z 50", crop), "codes": [{"text": "1Z50"}]}
    words = {
        "model": "tesseract_words_v1",
        "items": [
            {"text": "1Z", "confidence": 0.97, "bounds": [3, 2, 15, 9]},
            {"text": "50", "confidence": 0.85, "bounds": [27, 2, 19, 9]},
        ],
    }
    result = tool.execute({**inputs, "words": ValuePacket(words, crop)})
    assert result is not None and result.passed, tool.error
    assert result.outputs["report"]["confidence"]["status"] == "passed"

    words["items"][1]["confidence"] = 0.75
    result = tool.execute({**inputs, "words": ValuePacket(words, crop)})
    assert result is not None and not result.passed
    report = result.outputs["report"]
    assert report["text_matches"] and report["review"]["status"] == "match"
    assert not report["matched"]
    assert report["confidence"]["lowest"] == 0.75
    assert report["confidence"]["low_words"] == [
        {"word_index": 1, "text": "50", "confidence": 0.75, "bounds": [27, 2, 19, 9]},
    ]
    assert [reason["code"] for reason in result.fail_reasons] == [
        "label_word_confidence_below_minimum",
    ]
    assert result.drawings["Low-confidence printed words"].source == "words"

    for wrong_words, payload in (
        (words, {"spatial": frame([100, 40], "other")}),
        ({"model": words["model"], "items": words["items"][:1]}, crop),
    ):
        result = tool.execute({**inputs, "words": ValuePacket(wrong_words, payload)})
        assert result is not None and not result.passed
        assert [reason["code"] for reason in result.fail_reasons] == [
            "label_word_confidence_unavailable",
        ]
        assert result.outputs["report"]["confidence"]["lowest"] is None
        assert not result.drawings

    result = tool.execute(inputs)
    assert result.fail_reasons[0]["code"] == "label_word_confidence_unavailable"


@pytest.mark.local_examples
def test_photographed_equal_text_below_confidence_limit_is_highlighted_after_save_as(tmp_path):
    pytest.importorskip("zxingcpp")
    try:
        _executable()
    except ValidationError:
        pytest.skip("Tesseract executable unavailable")
    case = Path(__file__).resolve().parents[1] / "examples/applications/label_text_verification"
    relocated = tmp_path / "relocated"
    shutil.copytree(case, relocated)
    saved = tmp_path / "confidence review.json"
    with ProjectSession.open(relocated / "word_confidence.json") as session:
        session.save(saved)

    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        inner = graph.blocks["label_check"].graph
        for name, passed in (("IMG_8745.jpg", True), ("blurred_print_confidence.png", False)):
            graph.run()
            compared = inner.blocks["compare"].last_result
            assert compared is not None and compared.passed is passed
            report = compared.outputs["report"]
            assert report["text_matches"]
            final = graph.blocks["judge"].last_result
            assert final.final_judgment is passed
            assert final.payloads["judgment"]["ticket"]["value"] == name
            assert "skipped 0" in inner.blocks["overlay"].last_result.message
        assert report["confidence"]["lowest"] == pytest.approx(0.774, abs=0.02)
        assert [word["text"] for word in report["confidence"]["low_words"]] == ["50"]
        assert "Low-confidence printed words" in compared.drawings
        assert "label_word_confidence_below_minimum" in {
            reason["code"] for reason in final.fail_reasons
        }
        assert [(row["filename"], row["state"]) for row in graph.filmstrip.snapshot()] == [
            ("IMG_8745.jpg", "pass"), ("blurred_print_confidence.png", "fail"),
        ]
