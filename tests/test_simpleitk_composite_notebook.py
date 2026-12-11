"""Verify the published composite MRI workflow after relocation."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, metadata
from opencv_dataflow.simpleitk_image import same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_replay_composite_uses_frozen_asset_and_one_native_pass_per_volume(tmp_path):
    example = (
        Path(__file__).resolve().parents[1]
        / "examples/SimpleITK Tools/composite_transform_notebook"
    )
    path = tmp_path / "replay.json"
    registry = builtin_registry()
    original = Graph.load(example / "mri_replay_composite.json", registry)
    try:
        original.save(path)
    finally:
        original.close()

    graph = Graph.load(path, registry)
    try:
        assert validate_graph(graph)["valid"]
        read = graph.blocks["load_chain"]
        name, pin = (read.parameters[key] for key in ("path", "expected_sha256"))
        record_path = tmp_path / name
        assert record_path.read_bytes() == (example / name).read_bytes()
        assert hashlib.sha256(record_path.read_bytes()).hexdigest() == pin
        graph.filmstrip_enabled = True
        graph.set_run_profile("balanced")
        graph.run()
        blocks = tuple(graph.processing_blocks())
        assert not {block.id: block.error for block in blocks if block.state != "pass"}
        assert not any(block.type_id.startswith("sitk.register_") for block in blocks)

        def outputs(key):
            return graph.blocks[key].last_result.outputs

        loaded = outputs("load_chain")
        record = loaded["record"]
        assert loaded["transform"] is NO_VALUE
        assert record["model"] == "simpleitk_composite_transform_v1"
        spline_record, affine_record = record["stages"]
        assert spline_record["fit"]["block_type"] == "sitk.register_bspline"
        assert affine_record["fit"]["block_type"] == "sitk.register_translation"
        assert spline_record["moving_grid"] == affine_record["fixed_grid"]
        fixed = outputs("fixed")["image"].image
        spline = sitk.BSplineTransformInitializer(fixed, [3, 3, 3], 3)
        spline.SetParameters(spline_record["spline"]["coefficients"])
        affine = sitk.TranslationTransform(3, [row[-1] for row in affine_record["matrix"][:3]])
        native = sitk.CompositeTransform([affine, spline])

        for key, source, reference, expected_interpolation, interpolation in (
            ("aligned", "global_image", "fixed", "linear", sitk.sitkLinear),
            ("aligned_labels", "global_labels", "truth", "nearest", sitk.sitkNearestNeighbor),
        ):
            result = outputs(key)
            moving = outputs(source)["image"].image
            reference_image = outputs(reference)["image"].image
            assert same_geometry(result["image"].image, reference_image, tolerance=0)
            assert result["info"]["transform_revision"] == record["revision"]
            assert result["info"]["interpolation"] == expected_interpolation
            expected = sitk.Resample(moving, reference_image, native, interpolation)
            np.testing.assert_array_equal(
                sitk.GetArrayViewFromImage(result["image"].image),
                sitk.GetArrayViewFromImage(expected),
            )

        before, after = (outputs(key)["metrics"]["dice"] for key in ("before", "after"))
        assert before == pytest.approx(0.248, abs=0.001)
        assert after == pytest.approx(0.950, abs=0.002)
        panel = outputs("comparison")["image"]
        assert panel.shape == (51, 111)
        for start, key in ((0, "fixed_view"), (38, "moving_view"), (76, "aligned_view")):
            np.testing.assert_array_equal(panel[:, start : start + 35], outputs(key)["image"])
        rows = [row for row in graph.filmstrip.snapshot() if row["override"] is not None]
        assert len(rows) == 1 and rows[0]["state"] == "pass"
        assert rows[0]["ticket"] == metadata(panel)["ticket"]

        # Even valid JSON with the same embedded revision must match the pinned file bytes.
        with record_path.open("ab") as stream:
            stream.write(b"\n")
        assert read.execute({}) is None
        assert "differs from expected bytes" in read.error
    finally:
        graph.close()
