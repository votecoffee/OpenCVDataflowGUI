"""Verify the camera-space Data Matrix preflight and its real-photo graph."""

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.datamatrix_quality import DataMatrixPreflight

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/applications/datamatrix_preflight"


def test_rectangular_rotated_light_on_dark_symbol():
    # The four measured borders match an oriented rectangular 8 x 18 symbol.
    grid = np.full((8, 18), 220, np.uint8)
    grid[0, ::2] = 20
    grid[-1, :] = grid[:, 0] = 20
    grid[1::2, -1] = 20
    pixels = np.repeat(np.repeat(np.pad(grid, 2, constant_values=220), 6, axis=0), 6, axis=1)
    height = pixels.shape[0]
    image = cv2.rotate(255 - pixels, cv2.ROTATE_90_CLOCKWISE)
    record = {
        "symbology": "DataMatrix", "text": "fixture", "module_grid": [8, 18],
        "corners": [[height - 1 - y, x] for x, y in ((12, 12), (120, 12), (120, 60), (12, 60))],
    }
    check = DataMatrixPreflight(parameters={"polarity": "light_on_dark"})
    result = check.execute({"image": image, "codes": [record]})
    assert result is not None, check.error
    assert result.passed
    report = result.outputs["report"]["symbols"][0]
    assert list(report["edge_match_fraction"].values()) == [1] * 4
    assert report["estimated_pixels_per_module"] == pytest.approx(6)
    assert report["image_contrast"] == pytest.approx(200 / 255)
    assert report["quiet_observed_fraction"] == report["quiet_light_fraction"] == 1
    assert result.drawings["Data Matrix preflight"].objects[0].closed

    # A section of the visible margin has ink of the same polarity as the symbol.
    pixels[6:12, 12:120] = 20
    blocked = cv2.rotate(255 - pixels, cv2.ROTATE_90_CLOCKWISE)
    result = check.execute({"image": blocked, "codes": [record]})
    assert result is not None, check.error
    assert [reason["code"] for reason in result.fail_reasons] == ["datamatrix_quiet_dark"]

    grid[-2, -1], grid[-1, -1] = 140, 100
    pixels = np.repeat(np.repeat(np.pad(grid, 2, constant_values=220), 6, axis=0), 6, axis=1)
    right_corner = cv2.rotate(255 - pixels, cv2.ROTATE_90_CLOCKWISE)
    result = check.execute({"image": right_corner, "codes": [record]})
    assert result is not None and result.passed, check.error
    assert "Weak clock pairs" not in result.drawings

    check.parameters["minimum_clock_pair_contrast"] = 0.38
    result = check.execute({"image": right_corner, "codes": [record]})
    assert result is not None and not result.passed, check.error
    assert [reason["code"] for reason in result.fail_reasons] == ["datamatrix_clock_pair_contrast"]
    clock = result.outputs["report"]["symbols"][0]["clock_pair_contrast"]
    assert clock["top_clock"]["pairs_below_limit"] == []
    assert clock["right_clock"]["weakest_pair"] == [[17, 6], [17, 7]]
    pair, = clock["right_clock"]["pairs_below_limit"]
    assert pair["contrast"] == pytest.approx(40 / 255)
    assert len(result.drawings["Weak clock pairs"].objects) == 1
    check.parameters["minimum_clock_pair_contrast"] = pair["contrast"]
    result = check.execute({"image": right_corner, "codes": [record]})
    assert result is not None and result.passed, check.error

    del record["module_grid"]
    result = check.execute({"image": image, "codes": [record]})
    assert result is not None, check.error
    assert [reason["code"] for reason in result.fail_reasons] == ["datamatrix_grid_missing"]


@pytest.mark.local_examples
def test_saved_photo_project_preserves_tickets_and_decodes_failed_controls(tmp_path):
    pytest.importorskip("zxingcpp")
    case = tmp_path / "relocated"
    shutil.copytree(EXAMPLE, case, ignore=shutil.ignore_patterns("build_example.py"))
    manifest = json.loads((case / "provenance.json").read_text(encoding="utf-8"))
    with ProjectSession.open(case / "project.json") as session:
        graph = session.graph
        results = []
        for asset in manifest["assets"]:
            path = case / asset["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]
            graph.run()
            decode = graph.blocks["decode"].last_result
            check = graph.blocks["check"].last_result
            judge = graph.blocks["judge"].last_result
            review = graph.blocks["review"].last_result
            assert [(code["text"], code["module_grid"]) for code in decode.outputs["codes"]] == [
                ("case-165", [14, 14]),
            ]
            assert check.passed is asset["expected_pass"] is judge.passed
            assert check.payloads["report"]["ticket"]["value"] == path.name
            assert [reason["code"] for reason in check.fail_reasons] == (
                [asset["expected_reason"]] if asset["expected_reason"] else []
            )
            assert review is not None, graph.blocks["review"].error
            assert not np.array_equal(check.outputs["overlay"], cv2.imread(str(path)))
            results.append(check.outputs["report"]["symbols"][0])
        assert results[1]["image_contrast"] < 0.4 < results[0]["image_contrast"]
        assert 0 < results[2]["quiet_observed_fraction"] < 1
        assert results[2]["quiet_light_fraction"] == 1


@pytest.mark.local_examples
def test_local_clock_contrast_graph_preserves_decode_and_marks_pairs_after_save_as(tmp_path):
    pytest.importorskip("zxingcpp")
    case = tmp_path / "relocated"
    shutil.copytree(EXAMPLE, case)
    provenance = json.loads((case / "local_clock_contrast_provenance.json").read_bytes())
    assert hashlib.sha256((case / provenance["image"]).read_bytes()).hexdigest() == (
        provenance["image_sha256"]
    )
    saved = tmp_path / "saved_local_contrast.json"
    with ProjectSession.open(case / "local_clock_contrast.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        graph.filmstrip_enabled = True
        for filename, expected_pairs in (("01_clear_photo.png", 0), ("04_weak_clock_patch.png", 4)):
            graph.run()
            check = graph.blocks["check"].last_result
            symbol, = check.outputs["report"]["symbols"]
            assert symbol["text"] == "case-165"
            assert symbol["image_contrast"] > 0.6
            assert list(symbol["edge_match_fraction"].values()) == [1] * 4
            assert symbol["quiet_observed_fraction"] == symbol["quiet_light_fraction"] == 1
            top = symbol["clock_pair_contrast"]["top_clock"]
            assert len(top["pairs_below_limit"]) == expected_pairs
            assert symbol["clock_pair_contrast"]["right_clock"]["pairs_below_limit"] == []
            assert check.payloads["report"]["ticket"]["value"] == filename
            final = graph.blocks["judge"].last_result
            assert final.final_judgment is (expected_pairs == 0)
            assert [reason["code"] for reason in final.fail_reasons] == (
                ["datamatrix_clock_pair_contrast"] if expected_pairs else []
            )
        assert top["minimum_contrast"] == pytest.approx(58 / 255)
        assert len(check.drawings["Weak clock pairs"].objects) == 4
        x, y = np.rint(top["pairs_below_limit"][0]["camera_points"][0]).astype(int)
        source = graph.blocks["replay"].last_result.outputs["image"]
        assert not np.array_equal(check.outputs["overlay"][y, x], source[y, x])
        assert [row["state"] for row in graph.filmstrip.snapshot()] == ["pass", "fail"]
