"""Check numerical Code 128 scan-profile contracts without optional decoders."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

WIDTHS = [2, 1, 1, 2, 1, 4, 1, 1, 1, 3, 2, 3, 1, 3, 1, 1, 2, 3, 2, 3, 3, 1, 1, 1, 2]


def fixture(pitch=4, left=12, dark=20, light=240, irregular=False):
    widths = np.array(WIDTHS, dtype=int) * pitch
    if irregular:
        widths[:12:2] += 2
        widths[1:12:2] -= 2
    row = np.repeat(np.where(np.arange(len(widths)) % 2, light, dark).astype(np.uint8), widths)
    pixels = np.pad(row, (pitch * left, pitch * 12), constant_values=light)
    image = np.tile(pixels, (50, 1))
    start, end = pitch * left, pitch * left + len(row) - 1
    code = {
        "symbology": "Code128",
        "text": "test",
        "corners": [[start, 9], [end, 9], [end, 40], [start, 40]],
    }
    return image, code


def evaluate(image, records, **parameters):
    judge = builtin_registry().create("inspect.code128_preflight", parameters=parameters)
    result = judge.execute({"image": image, "codes": records})
    assert result is not None, judge.error
    return result


def test_estimates_run_grid_and_light_margins():
    image, code = fixture()
    result = evaluate(image, [code], margin_search_fraction=0.4)
    assert result.passed
    assert result.outputs["report"]["mode"] == "camera_image"
    for scan in result.outputs["report"]["symbols"][0]["scans"]:
        assert scan["estimated_modules"] == sum(WIDTHS) == 46
        assert scan["mean_pixels_per_module"] == pytest.approx(4, abs=0.03)
        assert scan["image_contrast"] == pytest.approx(220 / 255)
        assert scan["left_quiet_modules"] == pytest.approx(12, abs=0.2)
        assert scan["left_quiet_censored"]
    assert result.drawings["Code 128 preflight"].objects[0].closed


@pytest.mark.parametrize(
    ("fixture_parameters", "limits", "reason"),
    [
        ({"dark": 110, "light": 155}, {}, "code_preflight_contrast"),
        ({"left": 7}, {}, "code_preflight_quiet_zone"),
        ({"pitch": 2}, {"minimum_pixels_per_module": 3}, "code_preflight_resolution"),
        ({"irregular": True}, {"maximum_width_error_modules": 0.25}, "code_preflight_width"),
    ],
)
def test_separates_image_quality_failures(fixture_parameters, limits, reason):
    image, code = fixture(**fixture_parameters)
    result = evaluate(image, [code], **limits)
    assert not result.passed
    assert [failure["code"] for failure in result.fail_reasons] == [reason]


def test_rejects_missing_matching_symbols_and_separates_unobserved_core():
    image, code = fixture()
    no_code = evaluate(image, [code], target_prefix="OTHER", draw_overlay=False)
    assert not no_code.passed
    assert no_code.outputs["overlay"] is NO_VALUE
    assert no_code.fail_reasons[0]["code"] == "code_preflight_no_symbol"
    for point in code["corners"]:
        point[0] -= 60
    clipped = evaluate(image[:, 60:].copy(), [code])
    assert [reason["code"] for reason in clipped.fail_reasons] == ["code_preflight_unresolved"]


def test_rejects_spatial_and_ticket_disagreement():
    image, code = fixture()
    judge = builtin_registry().create("inspect.code128_preflight")
    size = list(image.shape[::-1])
    clock = TicketClock()
    first, other = clock.issue("camera"), clock.issue("camera")
    for context, error in [
        ({"ticket": other, "spatial": frame(size, "label")}, "current image ticket"),
        ({"ticket": first, "spatial": frame(size, "different")}, "share the image frame"),
    ]:
        image_packet = ValuePacket(image, {"ticket": first, "spatial": frame(size, "label")})
        codes_packet = ValuePacket([code], context)
        assert judge.execute({"image": image_packet, "codes": codes_packet}) is None
        assert error in judge.error


def test_uses_code_orientation_instead_of_image_axes():
    image, code = fixture()
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    code["corners"] = [[image.shape[0] - 1 - y, x] for x, y in code["corners"]]
    result = evaluate(rotated, [code])
    assert result.passed
    assert all(
        scan["estimated_modules"] == 46 for scan in result.outputs["report"]["symbols"][0]["scans"]
    )


def test_consecutive_failed_scans_are_independent_of_the_fraction():
    image, code = fixture()
    adjacent = image.copy()
    adjacent[22:26] = np.rint(image[22:26] * 0.33 + 85).astype(np.uint8)
    controls = {"scanlines": 9, "minimum_passing_scan_fraction": 0.75}
    rejected = evaluate(adjacent, [code], maximum_rejected_scan_run=1, **controls)
    symbol, = rejected.outputs["report"]["symbols"]
    assert symbol["passing_scan_fraction"] == pytest.approx(7 / 9)
    assert symbol["scan_fraction_passed"] and not rejected.passed
    assert symbol["rejected_scan_runs"] == [{"first_scan": 3, "scan_count": 2}]
    assert [r["code"] for r in rejected.fail_reasons] == ["code_preflight_rejected_scan_run"]
    assert sum("rejected_run_segment" in row for row in symbol["scans"]) == 2

    for limit in (-1, 2):
        accepted = evaluate(adjacent, [code], maximum_rejected_scan_run=limit, **controls)
        assert accepted.passed
        assert accepted.outputs["report"]["symbols"][0]["longest_rejected_scan_run"] == 2


@pytest.mark.local_examples
def test_photographed_scan_runs_after_relocation_and_save_as(tmp_path):
    pytest.importorskip("zxingcpp")
    root = Path(__file__).parents[1] / "examples/applications/code128_preflight"
    relocated = tmp_path / "label"
    shutil.copytree(root, relocated)
    saved = tmp_path / "label review.json"
    with ProjectSession.open(relocated / "scan_runs.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        for indices, longest in (([], 0), ([2, 6], 1), ([3, 4], 2)):
            graph.run()
            preflight = graph.blocks["preflight"].last_result
            assert preflight.outputs["decoded_count"] == 2
            symbol, = preflight.outputs["report"]["symbols"]
            assert symbol["text"].startswith("1Z")
            assert [i for i, row in enumerate(symbol["scans"]) if not row["passed"]] == indices
            assert symbol["longest_rejected_scan_run"] == longest
            assert symbol["scan_fraction_passed"]
            assert sum("rejected_run_segment" in row for row in symbol["scans"]) == (
                2 if longest == 2 else 0
            )
            final = graph.blocks["judge"].last_result
            assert final.passed is (longest < 2)
            assert {r["code"] for r in final.fail_reasons if r["code"].startswith("code_")} == (
                {"code_preflight_rejected_scan_run"} if longest == 2 else set()
            )
        strip = graph.filmstrip.snapshot()
        assert [row["state"] for row in strip] == ["pass", "pass", "fail"]
        assert all(row["thumbnail"] for row in strip)
