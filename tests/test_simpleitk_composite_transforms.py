"""Verify ordered compositions, persistence and grid binding."""

import json
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.calibration_revisions import digest
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage, geometry
from opencv_dataflow.simpleitk_transforms import (
    spline_transform_record,
    transform_for_images,
    transform_record,
)

sitk = pytest.importorskip("SimpleITK")

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/composite_transform"


def test_saved_spline_affine_composite_matches_independent_point_order(tmp_path):
    y, x = np.indices((25, 35))
    fixed = sitk.GetImageFromArray((x * x + y).astype(np.float32))
    fixed.SetSpacing((0.8, 1.2))
    fixed.SetDirection((0.0, -1.0, 1.0, 0.0))
    intermediate, moving = sitk.Image(fixed), sitk.Image(fixed)
    intermediate.SetOrigin((-0.25, 0.75))
    moving.SetOrigin((0.25, 1.0))
    spline = sitk.BSplineTransformInitializer(fixed, [2, 3], 3)
    coefficients = np.linspace(-0.8, 1.4, spline.GetNumberOfParameters()).tolist()
    spline.SetParameters(coefficients)
    matrix = [[1.04, 0.1, 0.2], [0.0, 0.91, 0.5], [0.0, 0.0, 1.0]]
    affine = sitk.AffineTransform([1.04, 0.1, 0.0, 0.91], [0.2, 0.5])
    fit = dict(
        block_type="fixture",
        backend="SimpleITK",
        backend_version=sitk.Version_VersionString(),
        settings={},
        diagnostics={},
    )
    sampling = dict(
        interpolation="linear", output_type="float32", outside="constant", outside_value=0.0
    )
    first = spline_transform_record(
        {
            "order": 3,
            "grid": geometry(spline.GetCoefficientImages()[0]),
            "coefficients": coefficients,
        },
        geometry(fixed),
        geometry(intermediate),
        fit,
        None,
    )
    second = transform_record(matrix, geometry(intermediate), geometry(moving), fit, sampling)
    registry = builtin_registry()
    composer = registry.create("sitk.compose_transforms")
    assert composer.execute({"first": second, "second": first}) is None
    assert "intermediate grids" in composer.error
    record = composer.execute({"first": first, "second": second}).outputs["record"]
    assert record["resampling"] == sampling
    path = tmp_path / "chain.json"
    writer = registry.create("sitk.save_transform", parameters={"path": str(path)})
    assert writer.execute({"record": record}) is not None, writer.error
    reader = registry.create("sitk.load_transform", parameters={"path": str(path)})
    outputs = reader.execute({}).outputs
    assert outputs["transform"] is NO_VALUE
    assert outputs["record"] == record

    actual, bare_matrix = transform_for_images(sitk, outputs["record"], fixed, moving)
    assert bare_matrix is None
    for index in ((4, 10), (19, 12), (24, 18)):
        point = fixed.TransformIndexToPhysicalPoint(index)
        expected = affine.TransformPoint(spline.TransformPoint(point))
        reversed_point = spline.TransformPoint(affine.TransformPoint(point))
        assert np.linalg.norm(np.subtract(expected, reversed_point)) > 0.01
        np.testing.assert_allclose(actual.TransformPoint(point), expected, rtol=0, atol=1e-12)
    sampler = registry.create("sitk.resample", parameters={"resampling_settings": "record"})
    replay = sampler.execute(
        {
            "image": MedicalImage(moving),
            "reference": MedicalImage(fixed),
            "transform": outputs["record"],
        }
    )
    assert sampler.state == "pass", sampler.error
    reference = sitk.Resample(
        moving, fixed, sitk.CompositeTransform([affine, spline]), sitk.sitkLinear
    )
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(replay.outputs["image"].image), sitk.GetArrayFromImage(reference)
    )

    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["stages"][0]["spline"]["coefficients"][0] += 0.5
    del edited["revision"]
    edited["revision"] = digest(edited)
    path.write_text(json.dumps(edited), encoding="utf-8")
    assert reader.execute({}) is None
    assert "revision does not match" in reader.error


def test_mri_chain_asset_is_copied_and_replayed_without_refitting(tmp_path):
    path = tmp_path / "replay.json"
    registry = builtin_registry()
    original = Graph.load(_EXAMPLE / "hippocampus_001.json", registry)
    try:
        original.save(path)
    finally:
        original.close()
    artifact = "hippocampus_001.composite.transform.json"
    assert (tmp_path / artifact).read_bytes() == (_EXAMPLE / artifact).read_bytes()
    graph = Graph.load(path, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        blocks = tuple(graph.processing_blocks())
        assert all(block.state == "pass" for block in blocks)
        assert not any(block.type_id.startswith("sitk.register_") for block in blocks)
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] > 0.92
        assert (
            graph.blocks["recover_image"].last_result.outputs["info"]["interpolation"] == "linear"
        )
        assert (
            graph.blocks["recover_labels"].last_result.outputs["info"]["interpolation"] == "nearest"
        )
    finally:
        graph.close()
