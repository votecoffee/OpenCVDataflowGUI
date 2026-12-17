"""Replay the anchored relief example from its bundled real-light assets."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CASE = EXAMPLES / "Simple Plugins/surface_enhance/anchored_relief"


@pytest.mark.local_examples
def test_martine_relief_withholds_disconnected_heights_after_save_as(tmp_path):
    case = tmp_path / "moved case"
    shutil.copytree(CASE, case)
    assets = case / "assets"
    original = json.loads((assets / "martine_orthographic_capture.json").read_bytes())
    variant = json.loads((assets / "martine_withheld_band_capture.json").read_bytes())
    assert original.pop("capture_id") != variant.pop("capture_id")
    original_lights, variant_lights = original.pop("lights"), variant.pop("lights")
    assert original == variant
    assert len(original_lights) == len(variant_lights) == 12
    for source, control in zip(original_lights, variant_lights, strict=True):
        observed = np.load(assets / source.pop("image"), allow_pickle=False)
        withheld = np.load(assets / control.pop("image"), allow_pickle=False)
        assert source == control
        assert np.isfinite(observed).all()
        assert np.isnan(withheld[:, 34:37]).all()
        np.testing.assert_array_equal(withheld[:, :34], observed[:, :34])
        np.testing.assert_array_equal(withheld[:, 37:], observed[:, 37:])

    registry = builtin_registry()
    saved_as = tmp_path / "saved relief.json"
    graph = Graph.load(case / "project.json", registry)
    try:
        graph.save(saved_as)
    finally:
        graph.close()

    graph = Graph.load(saved_as, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        original_relief = graph.blocks["relief"].last_result
        gap_relief = graph.blocks["relief_band"].last_result
        original_report = original_relief.outputs["report"]
        gap_report = gap_relief.outputs["report"]
        assert original_relief.passed and not gap_relief.passed
        assert original_report["grid"] == gap_report["grid"]
        assert original_report["datum_pixel"] == gap_report["datum_pixel"] == [28, 28]
        assert original_report["datum_height"] == gap_report["datum_height"]
        assert original_report["footprint_cells"] == gap_report["footprint_cells"] == 3249
        assert original_report["reason_counts"]["valid"] == 3247
        assert gap_report["component_count"] == 2
        assert gap_report["coverage"] == pytest.approx(1937 / 3249)
        assert gap_report["reason_counts"] == {
            "outside": 0, "unobserved": 173, "grazing": 0,
            "unanchored": 1139, "rejected": 0, "valid": 1937,
        }

        heights = gap_relief.outputs["height"]
        valid = gap_relief.outputs["valid"] != 0
        np.testing.assert_array_equal(valid, np.isfinite(heights))
        assert np.isnan(heights[:, 34:]).all()
        assert heights[28, 28] == gap_report["datum_height"]
        surface = gap_relief.outputs["surface"]
        assert surface.frame == "camera" and surface.units == "mm"
        x, y = surface.pixels.astype(int).T
        assert len(surface.points) == 1937
        assert np.all(x < 34)
        np.testing.assert_allclose(surface.points[:, 2], heights[y, x], atol=0.001)
        assert surface.colors.shape == (1937, 3)
        overlay = gap_relief.outputs["overlay"]
        np.testing.assert_array_equal(overlay[12, 35], (72, 82, 94))
        np.testing.assert_array_equal(overlay[12, 45], (238, 163, 49))
    finally:
        graph.close()
