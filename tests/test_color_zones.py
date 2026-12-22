"""Targeted checks for multi-zone color judgment and coverage."""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame


def recipe(name, rectangle, reference, limit=1.0):
    return {
        "name": name,
        "rectangle": rectangle,
        "reference_lab": reference,
        "maximum_delta_e": limit,
    }


def color_image():
    image = np.full((12, 20, 3), [119, 70, 31], dtype=np.uint8)
    image[:, 10:] = [37, 81, 144]
    colors = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return image, colors[0, 0].tolist(), colors[0, -1].tolist()


def tool(zones, **parameters):
    return builtin_registry().create(
        "inspect.verify_color_zones", parameters={"zones": zones, **parameters}
    )


def test_color_zones_report_independent_decisions_and_retain_source_packet():
    image, blue, amber = color_image()
    block = tool(
        [recipe("Blue", [1, 1, 8, 8], blue, limit=0), recipe("Changed", [11, 1, 8, 8], blue)]
    )
    context = {"spatial": frame([20, 12], "camera")}
    result = block.execute({"image": ValuePacket(image, context)})
    assert result is not None, block.error
    rows = result.outputs["report"]["zones"]
    assert not result.outputs["matched"]
    assert rows[0]["passed"] and rows[0]["delta_e"] == pytest.approx(0, abs=1e-6)
    assert rows[1]["mean_lab"] == pytest.approx(amber, abs=0.002)
    assert rows[1]["delta_e"] > 10
    assert result.fail_reasons == [
        {
            "code": "color_zone_delta_e",
            "message": f"Changed: Delta E {rows[1]['delta_e']:.2f} exceeds 1",
        }
    ]
    np.testing.assert_array_equal(result.outputs["image"], image)
    assert result.payloads["image"]["spatial"] == context["spatial"]
    assert set(result.drawings) == {"Blue", "Changed"}


def test_clip_gate_and_mask_require_fraction_of_entire_zone():
    image, blue, _ = color_image()
    image[1:9, 1:3] = 255
    mask = np.full(image.shape[:2], 255, np.uint8)
    mask[1:9, 8] = 0
    block = tool(
        [recipe("Coverage", [1, 1, 8, 8], blue)],
        maximum_lightness=95.0,
        minimum_usable_fraction=0.625,
        minimum_pixels=40,
    )
    result = block.execute({"image": image, "mask": mask})
    assert result is not None, block.error
    row = result.outputs["report"]["zones"][0]
    assert result.passed and row["selected_pixels"] == 56 and row["usable_pixels"] == 40
    mask[1, 7] = 0
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and not result.passed
    row = result.outputs["report"]["zones"][0]
    assert row["reason"] == "color_zone_insufficient_pixels" and row["delta_e"] is None
    assert row["usable_pixels"] == 39


def test_zone_is_not_silently_clipped_or_moved_to_another_grid():
    image, blue, _ = color_image()
    block = tool([recipe("Outside", [18, 1, 8, 8], blue)])
    result = block.execute({"image": image})
    assert result is not None and not result.passed
    row = result.outputs["report"]["zones"][0]
    assert row["reason"] == "color_zone_outside_image" and row["total_pixels"] == 64
    assert not result.drawings

    mask = np.zeros(image.shape[:2], np.uint8)
    assert (
        block.execute(
            {
                "image": ValuePacket(image, {"spatial": frame([20, 12], "camera")}),
                "mask": ValuePacket(mask, {"spatial": frame([20, 12], "unrelated")}),
            }
        )
        is None
    )
    assert "same capture grid" in block.error


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"rectangle": [0, 0, True, 10]}, "whole-pixel"),
        ({"reference_lab": [101, 0, 0]}, "invalid Lab"),
        ({"maximum_delta_e": -0.01}, "must be in"),
        ({"tiles": {"grid": [8, 9], "maximum_delta_e": 22}}, "fit the rectangle"),
        ({"tiles": {"grid": [2, 2], "maximum_delta_e": -1}}, "tile maximum_delta_e"),
        ({"maximum_lab_stddev": [True, None, None]}, "maximum_lab_stddev"),
        ({"maximum_lab_stddev": [None, 8]}, "three Lab limits"),
    ],
)
def test_invalid_zone_configuration_is_flagged(change, expected):
    with pytest.raises(ValueError, match=expected):
        block = tool([{**recipe("Zone", [0, 0, 8, 8], [20, 0, 0]), **change}])
        block.validate_parameters()


def test_duplicate_names_and_reversed_lightness_range_are_flagged():
    zone = recipe("Target", [0, 0, 8, 8], [20, 0, 0])
    with pytest.raises(ValueError, match="unique"):
        tool([zone, zone]).validate_parameters()
    with pytest.raises(ValueError, match="Minimum L"):
        tool([zone], minimum_lightness=90, maximum_lightness=10).validate_parameters()


def test_local_color_and_coverage_gates_use_the_same_zone_mask():
    image, blue, _ = color_image()
    image[:4, 4:8] = image[0, 10]
    mask = np.full(image.shape[:2], 255, np.uint8)
    mask[:4, :4] = 0
    zone = recipe("Local", [0, 0, 8, 8], blue, limit=200)
    zone["tiles"] = {"grid": [2, 2], "maximum_delta_e": 5}
    block = tool([zone], metric="cie76")
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and not result.passed, block.error
    row, = result.outputs["report"]["zones"]
    assert row["usable_fraction"] == 0.75 and row["delta_e"] <= 200
    hidden, changed, clear_a, clear_b = row["local"]["tiles"]
    assert hidden["usable_pixels"] == 0 and hidden["delta_e"] is None
    assert changed["delta_e"] > 5
    assert clear_a["passed"] and clear_b["passed"]
    assert [reason["code"] for reason in result.fail_reasons] == [
        "color_zone_tile_insufficient_pixels", "color_zone_tile_delta_e",
    ]
    assert len(result.drawings["Local"].objects) == 4

    block.set_graphics_mode("off")
    block.parameters["zones"][0]["tiles"]["maximum_delta_e"] = changed["delta_e"]
    result = block.execute({"image": image, "mask": mask})
    assert result is not None and not result.passed and not result.drawings
    assert [reason["code"] for reason in result.fail_reasons] == [
        "color_zone_tile_insufficient_pixels",
    ]


def test_lab_spread_limit_uses_the_same_selected_pixels_as_the_mean():
    lab = np.zeros((8, 8, 3), dtype=np.float32)
    lab[:, ::2, 0], lab[:, 1::2, 0] = 40, 60
    image = ImageArray(lab, "lab")
    zone = recipe("Variation", [0, 0, 8, 8], [50, 0, 0], limit=10)
    zone.update(
        maximum_lab_stddev=[9, None, None], tiles={"grid": [2, 2], "maximum_delta_e": 10},
    )
    block = tool([zone], metric="cie76", minimum_usable_fraction=0.5)
    result = block.execute({"image": image})
    assert result is not None and not result.passed, block.error
    row, = result.outputs["report"]["zones"]
    assert row["delta_e"] == 0 and row["local"]["maximum_measured_delta_e"] == 0
    assert row["standard_deviation_lab"] == [10, 0, 0]
    assert row["stddev_exceeded_channels"] == ["L*"]
    assert "uneven L*" in result.drawings["Variation"].objects[1].text
    assert [r["code"] for r in result.fail_reasons] == ["color_zone_nonuniform"]

    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:, ::2] = 255
    selected = block.execute({"image": image, "mask": mask})
    assert selected.passed
    assert selected.outputs["report"]["zones"][0]["standard_deviation_lab"] == [0, 0, 0]
    empty = block.execute({"image": image, "mask": np.zeros_like(mask)})
    row, = empty.outputs["report"]["zones"]
    assert not empty.passed and row["stddev_exceeded_channels"] is None
    assert row["reason"] == "color_zone_insufficient_pixels"
    block.parameters["zones"][0]["maximum_lab_stddev"] = [10, None, None]
    assert block.execute({"image": image}).passed


@pytest.mark.local_examples
def test_photographed_uniformity_replay_after_relocation_and_save_as(tmp_path):
    case = Path(__file__).parents[1] / "examples/applications/pcb_color_inspection"
    relocated = tmp_path / "pcb colors"
    shutil.copytree(case, relocated)
    saved = tmp_path / "saved_uniformity.json"
    with ProjectSession.open(relocated / "color_uniformity.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        selected = ("visa-pcb2-0000.png", "visa-pcb2-0621.png",
                    "uniformity_low_variation.png", "uniformity_mottled.png")
        for filename, expected in zip(selected, (6.11, 9.85, 10.54, 15.23), strict=True):
            graph.run()
            result = graph.blocks["material_check"].last_result
            assert result is not None, graph.blocks["material_check"].error
            assert result.payloads["report"]["ticket"]["value"] == filename
            right = result.outputs["report"]["zones"][0]
            assert right["name"] == "Right solder mask"
            assert right["usable_pixels"] == 260 and right["delta_e"] <= 7
            assert all(tile["passed"] for tile in right["local"]["tiles"])
            assert right["standard_deviation_lab"][0] == pytest.approx(expected, abs=0.08)
            assert right["stddev_exceeded_channels"] == (["L*"] if expected > 12 else [])
            final = graph.blocks["judge"].last_result
            assert final.passed is (expected < 12)
            assert {reason["code"] for reason in final.fail_reasons} == (
                {"core.toolblock.failed", "color_zone_nonuniform"} if expected > 12 else set()
            )
        strip = graph.filmstrip.snapshot()
        assert [row["state"] for row in strip] == ["pass", "pass", "pass", "fail"]
        assert all(row["thumbnail"] for row in strip)


@pytest.mark.local_examples
def test_photographed_local_color_replay_stays_ticketed_after_save_as(tmp_path):
    case = Path(__file__).parents[1] / "examples/applications/pcb_color_inspection"
    saved = tmp_path / "saved_local_color.json"
    with ProjectSession.open(case / "local_color.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        checks = (
            ("visa-pcb2-0000.png", None, None),
            ("visa-pcb2-0621.png", None, None),
            ("local_amber_mask.png", "color_zone_tile_delta_e", [344, 103, 5, 6]),
            ("local_glare_mask.png", "color_zone_tile_insufficient_pixels", [339, 103, 5, 6]),
        )
        for filename, reason, rect in checks:
            graph.run()
            result = graph.blocks["material_check"].last_result
            assert result.payloads["report"]["ticket"]["value"] == filename
            right = result.outputs["report"]["zones"][0]
            assert right["delta_e"] <= 7 and right["usable_fraction"] >= 0.8
            assert len(right["local"]["tiles"]) == 8
            assert right["reason"] == reason
            final = graph.blocks["judge"].last_result
            assert final.final_judgment is (reason is None)
            failed = [tile for tile in right["local"]["tiles"] if not tile["passed"]]
            if reason:
                assert reason in {entry["code"] for entry in final.fail_reasons}
                assert [tile["rectangle"] for tile in failed] == [rect]
            else:
                assert failed == []
            assert graph.blocks["review"].last_result is not None
        assert [row["state"] for row in graph.filmstrip.snapshot()] == [
            "pass", "pass", "fail", "fail",
        ]
