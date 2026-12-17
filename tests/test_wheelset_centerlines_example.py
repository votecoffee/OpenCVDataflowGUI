"""Rasterize open geometry and compare real wheelset fits on the publisher grid."""

import hashlib
import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame, metadata
from opencv_dataflow.simple_plugin_bundles import BUNDLE_DIRECTORY, BUNDLES
from opencv_dataflow.tickets import TicketClock

CASE = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/laser_profile"


def test_open_polylines_preserve_gaps_grid_and_ticket():
    block = builtin_registry().create("collection.rasterize_polylines")
    ticket = TicketClock().issue("lines")
    context = {"spatial": frame([12, 9], "image-source"), "ticket": ticket}
    paths = {
        "units": "pixels",
        "image_size": [12, 9],
        "items": [
            {"pixels": [[1, 1], [1, 5], [5, 5]]},
            {"pixels": [[8, 5], [10, 5]]},
        ],
    }
    block.execute({"lines": ValuePacket(paths, context)})
    assert block.state == "pass", block.error
    mask = block.last_result.outputs["mask"]
    expected = np.zeros((9, 12), dtype=np.uint8)
    expected[1:6, 1] = expected[5, 1:6] = expected[5, 8:11] = 255
    np.testing.assert_array_equal(mask, expected)
    assert metadata(mask)["spatial"] == context["spatial"]
    assert metadata(mask)["ticket"] == ticket

    block.execute({"lines": ValuePacket(dict(paths, image_size=[13, 9]), context)})
    assert block.state == "error" and "dimensions" in block.error
    assert block.last_result is None

    block.execute({"lines": ValuePacket(dict(paths, items=[]), context)})
    assert block.state == "pass" and not block.last_result.outputs["mask"].any()


@pytest.mark.local_examples
@pytest.mark.parametrize(
    ("case", "segment_count", "matched", "covered", "passed"),
    [
        ("project.json", 87, 6878, 8248, True),
        ("wli_1000.json", 110, 6034, 7272, False),
        ("wli_2212.json", 127, 5744, 7068, False),
        ("wli_3211.json", 131, 6514, 7896, True),
    ],
)
def test_bundled_wli_guides_keep_disjoint_fit_and_reference_coverage(
    tmp_path, case, segment_count, matched, covered, passed,
):
    moved = tmp_path / "wheelset"
    shutil.copytree(CASE / "wheelset_centerlines", moved)
    provenance = json.loads((moved / "provenance.json").read_bytes())[case]
    for source in (provenance["image"], provenance["reference"]):
        path = moved / "assets" / source["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
    registry = builtin_registry()
    target = tmp_path / "saved.json"
    graph = Graph.load(moved / case, registry)
    try:
        graph.save(target)
    finally:
        graph.close()
    graph = Graph.load(target, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        stripes = graph.blocks["stripes"]
        baseline = (CASE / "inspection" / Path(provenance["extension_of"]).name).read_bytes()
        old = next(row for row in json.loads(baseline)["blocks"] if row["id"] == "stripes")
        assert stripes.parameters == {**stripes.defaults, **old["parameters"]}
        package = importlib.import_module(type(stripes).__module__)
        wheel, expected = BUNDLES["opencv_simple_laser_profile"]
        assert Path(package.__file__).is_relative_to(BUNDLE_DIRECTORY / wheel)
        assert hashlib.sha256((BUNDLE_DIRECTORY / wheel).read_bytes()).hexdigest() == expected
        assert stripes.last_result.outputs["report"]["fitted_segments"] == segment_count

        result = graph.blocks["compare"].last_result
        data = result.outputs["measurements"]
        assert data["matched_sample_count"] == matched
        assert data["covered_reference_count"] == covered
        assert data["unexpected_count"] > 0 and data["missed_count"] > 0
        assert result.outputs["precision"] > 0.95
        assert result.passed is passed
        judgment = graph.blocks["judgment"].last_result.outputs["judgment"]
        codes = [entry["code"] for entry in judgment["fail_reasons"]]
        assert codes == ([] if passed else ["edge_recall_below_minimum"])
        tickets = graph.ticket_results.snapshot()["tickets"]
        assert [(row["ticket"]["value"], row["status"]) for row in tickets] == [
            (provenance["image"]["file"], "final_pass" if passed else "final_fail"),
        ]
        filmstrip = graph.filmstrip.snapshot()
        assert len(filmstrip) == 1 and filmstrip[0]["override"] is not None
        assert filmstrip[0]["thumbnail"] != filmstrip[0]["source_thumbnail"]
    finally:
        graph.close()
