"""Replay a measured T-LESS cloud and compare two measurement footprints."""

import hashlib
import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CASE = EXAMPLES / "Simple Plugins/3d_measure/height_map_raster"


@pytest.mark.local_examples
def test_real_height_map_volume_withholds_totals_across_depth_gap(tmp_path):
    folder = tmp_path / "relocated volume example"
    shutil.copytree(CASE, folder)
    provenance = json.loads((folder / "tless_volume_provenance.json").read_bytes())
    for relpath, expected in provenance["files_sha256"].items():
        assert hashlib.sha256((folder / relpath).read_bytes()).hexdigest() == expected

    registry = builtin_registry()
    saved_as = tmp_path / "saved volume.json"
    graph = Graph.load(folder / "project.json", registry)
    try:
        graph.save(saved_as)
    finally:
        graph.close()

    graph = Graph.load(saved_as, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        measured = graph.blocks["T-LESS"].last_result.outputs
        reference = graph.blocks["reference"].last_result.outputs
        assert measured["grid"] == reference["grid"]
        assert np.isfinite(reference["height"]).all()
        cell_area = measured["grid"]["pitch_x"] * measured["grid"]["pitch_y"]
        for name, total, count, volume in [
            ("supported", 400, 400, 31438.4),
            ("extended", 975, 590, 44958.8),
        ]:
            result = graph.blocks[name].last_result
            report = result.outputs["report"]
            mask = cv.imdecode(
                np.frombuffer(
                    (folder / f"assets/tless_{name}.png").read_bytes(), dtype=np.uint8
                ),
                cv.IMREAD_GRAYSCALE,
            ) != 0
            valid = mask & np.isfinite(measured["height"])
            np.testing.assert_array_equal(result.outputs["valid"] != 0, valid)
            delta = measured["height"][valid] - reference["height"][valid]
            np.testing.assert_allclose(result.outputs["difference"][valid], delta)
            assert np.isnan(result.outputs["difference"][~valid]).all()
            assert (report["footprint_cells"], report["measured_cells"]) == (total, count)
            assert report["coverage"] == pytest.approx(count / total)
            assert report["volume_units"] == "mm^3"
            assert report["observed"]["net"] == pytest.approx(delta.sum() * cell_area)
            assert report["observed"]["removed"] == pytest.approx(volume, abs=0.1)
            assert result.passed == (count == total)
            cloud = result.outputs["surface"]
            assert len(cloud.points) == count and cloud.units == "mm"
            x, y = cloud.pixels.T
            assert valid[y, x].all()
            if count == total:
                assert result.outputs["net"] == report["totals"]["net"]
            else:
                assert report["totals"] is None
                assert all(result.outputs[key] is NO_VALUE for key in ("added", "removed", "net"))
                overlay = result.outputs["overlay"]
                assert np.count_nonzero(np.any(overlay[mask & ~valid], axis=-1)) == total - count
    finally:
        graph.close()
