"""Verify barcode quantity matching, ticket ownership and the saved photograph replay."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.barcode_manifest import VerifyBarcodeManifest
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock


def test_manifest_preserves_exact_text_and_reports_each_count_difference():
    block = VerifyBarcodeManifest(parameters={"required_counts": {"Lot A": 2, "0007": 1}})
    codes = [{"text": text} for text in ("Lot A", "lot A", "0007", "0007", "7")]
    result = block.execute({"codes": codes})
    assert result is not None, block.error
    report = result.outputs["report"]
    assert report["missing"] == {"Lot A": 1}
    assert report["surplus"] == {"0007": 1}
    assert report["unlisted"] == {"lot A": 1, "7": 1}
    assert result.outputs["match_fraction"] == pytest.approx(2 / 3)
    assert {reason["code"] for reason in result.fail_reasons} == {
        "barcode_manifest_missing", "barcode_manifest_surplus", "barcode_manifest_unlisted",
    }

    block.parameters["unlisted"] = "allow"
    result = block.execute({"codes": codes})
    assert not result.passed
    assert result.outputs["report"]["unlisted"] == report["unlisted"]
    matched = block.execute({"codes": [
        {"text": text} for text in ("Lot A", "Lot A", "0007", "unlisted")
    ]})
    assert matched.passed
    assert matched.outputs["match_fraction"] == 1


def test_wired_manifest_overrides_config_and_checks_correlated_tickets():
    block = VerifyBarcodeManifest(parameters={"required_counts": {"OTHER": 3}})
    time = TicketClock()
    ticket = time.issue("photo")
    same_ticket = {"ticket": ticket}
    spatial = frame([100, 160], "source")
    codes = ValuePacket([{"text": "A"}], {"spatial": spatial, **same_ticket})
    result = block.execute({"codes": codes, "manifest": ValuePacket({"A": 1}, same_ticket)})
    assert result is not None and result.passed, block.error
    assert result.payloads["report"]["ticket"] == ticket
    assert result.payloads["report"]["spatial"] == spatial
    different = ValuePacket({"A": 1}, {"ticket": time.issue("photo")})
    assert block.execute({"codes": codes, "manifest": different}) is None
    assert "same ticket" in block.error
    expected = block.execute({"codes": []})
    assert not expected.passed and expected.outputs["report"]["missing"] == {"OTHER": 3}


@pytest.mark.parametrize("manifest", [{}, {"A": True}, {"A": 1024, "B": 1}, {"": 1}])
def test_invalid_manifests_do_not_default_to_empty_acceptance(manifest):
    block = VerifyBarcodeManifest()
    assert block.execute({"codes": [], "manifest": manifest}) is None
    assert block.error_kind == "invalid"


def test_placement_uses_one_read_per_rectangle_and_preserves_quantity_verdict():
    block = VerifyBarcodeManifest(parameters={
        "required_counts": {"A": 1, "B": 1},
        "placements": [
            {"name": "Left", "text": "A", "rectangle": [0, 0, 50, 40]},
            {"name": "Right", "text": "B", "rectangle": [50, 0, 50, 40]},
        ],
    })
    left = {"text": "A", "corners": [[10, 10], [20, 10], [20, 20], [10, 20]]}
    seam = {"text": "B", "corners": [[45, 10], [55, 10], [55, 20], [45, 20]]}
    context = {"spatial": frame([100, 60], "source")}
    result = block.execute({"codes": ValuePacket([left, seam], context)})
    assert result is not None and result.passed, block.error
    review = result.outputs["report"]["placement_check"]
    assert [slot["status"] for slot in review["slots"]] == ["match", "match"]
    assert review["slots"][1]["reads"][0]["center"] == [50, 15]

    result = block.execute({"codes": ValuePacket([left, {**left, "text": "B"}], context)})
    assert not result.passed
    assert result.outputs["match_fraction"] == 1
    review = result.outputs["report"]["placement_check"]
    assert [slot["status"] for slot in review["slots"]] == ["ambiguous", "missing"]
    assert {reason["code"] for reason in result.fail_reasons} == {"barcode_manifest_wrong_position"}

    result = block.execute({"codes": ValuePacket([left, {"text": "B"}], context)})
    assert not result.passed
    assert result.outputs["report"]["placement_check"]["unlocated_indices"] == [1]
    assert "barcode_manifest_position_unavailable" in {r["code"] for r in result.fail_reasons}

    result = block.execute({"codes": [left, seam]})
    assert not result.passed
    assert result.outputs["report"]["placement_check"]["image_size"] is None
    assert {r["code"] for r in result.fail_reasons} == {"barcode_manifest_position_unavailable"}


def test_placement_rejects_overlapping_rectangles_at_configuration():
    block = VerifyBarcodeManifest(parameters={
        "required_counts": {"A": 2},
        "placements": [
            {"name": "Left", "text": "A", "rectangle": [0, 0, 50, 40]},
            {"name": "Right", "text": "A", "rectangle": [49, 0, 50, 40]},
        ],
    })
    assert block.execute({"codes": []}) is None
    assert block.error_kind == "invalid"
    assert "overlap" in block.error


@pytest.mark.local_examples
def test_photographed_placements_distinguish_swapped_codes_after_save_as(tmp_path):
    pytest.importorskip("zxingcpp")
    case = Path(__file__).resolve().parents[1] / "examples/applications/barcode_placement"
    relocated = tmp_path / "relocated"
    shutil.copytree(case, relocated)
    saved_as = tmp_path / "reopened.json"
    with ProjectSession.open(relocated / "project.json") as project:
        project.save(saved_as)

    with ProjectSession.open(saved_as) as project:
        graph = project.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        statuses = (["match", "match"], ["wrong_text", "wrong_text"])
        for expected_pass, expected_statuses in zip((True, False), statuses, strict=True):
            graph.run()
            comparison = graph.blocks["manifest"].last_result
            assert comparison.outputs["match_fraction"] == 1
            assert comparison.passed is expected_pass
            report = comparison.outputs["report"]
            assert report["observed_counts"] == report["required_counts"]
            assert [s["status"] for s in report["placement_check"]["slots"]] == expected_statuses
            assert "skipped 0" in graph.blocks["overlay"].last_result.message
            final = graph.blocks["judge"].last_result.outputs["judgment"]
            assert final["passed"] is expected_pass
            assert {r["code"] for r in final["fail_reasons"]} == (
                set() if expected_pass else {"barcode_manifest_wrong_position"}
            )
        filmstrip = graph.filmstrip.snapshot()
        assert {row["filename"]: row["state"] for row in filmstrip} == {
            "01_as_photographed.png": "pass", "02_swapped.png": "fail",
        }
        assert all(row["thumbnail"] for row in filmstrip)


@pytest.mark.local_examples
@pytest.mark.parametrize("filename", ["project.json", "full_sheet.json"])
def test_photographed_manifest_survives_relocation_and_save_as(tmp_path, filename):
    pytest.importorskip("zxingcpp")
    case = Path(__file__).resolve().parents[1] / "examples/applications/datamatrix_manifest"
    relocated = tmp_path / "relocated"
    shutil.copytree(case, relocated)
    doc = json.loads((relocated / "assets/provenance.json").read_bytes())
    photo = relocated / "assets" / doc["prepared_photo"]
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == doc["prepared_photo_sha256"]
    saved_as = tmp_path / "reopened.json"
    with ProjectSession.open(relocated / filename) as project:
        project.save(saved_as)

    with ProjectSession.open(saved_as) as project:
        graph = project.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        expected_pass = filename == "project.json"
        manifest = graph.blocks["tiled_manifest"].last_result.outputs["report"]
        assert manifest["observed_count"] == 32
        assert manifest["passed"] is expected_pass
        if expected_pass:
            whole = graph.blocks["whole_manifest"].last_result.outputs["report"]
            assert whole["observed_count"] == 25
            assert whole["missing"] == {"case-117": 1}
            assert manifest["matched_count"] == manifest["required_count"] == 3
        else:
            assert manifest["matched_count"] == 31
            assert manifest["required_count"] == 56
            assert sum(manifest["missing"].values()) == 25
            assert manifest["unlisted"] == {"case-229": 1}
            assert not manifest["surplus"]
        final = graph.blocks["judge"].last_result.outputs["judgment"]
        assert final["passed"] is expected_pass
        assert {r["code"] for r in final["fail_reasons"]} == (
            set() if expected_pass else {"barcode_manifest_missing", "barcode_manifest_unlisted"}
        )
        [row] = graph.filmstrip.snapshot()
        assert row["state"] == ("pass" if expected_pass else "fail")
        assert row["filename"] == photo.name
        assert row["thumbnail"]
        assert "skipped 0" in graph.blocks["overlay"].last_result.message
