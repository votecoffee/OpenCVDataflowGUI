"""Verify persisted fit integrity, grid binding and deterministic replay."""

import json
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/saved_transform_replay"


def _registration_pair():
    y, x = np.indices((34, 39))
    values = 28 * np.exp(-((x - 12) ** 2 + (y - 16) ** 2) / 20)
    values += 42 * np.exp(-((x - 27) ** 2 + 0.7 * (y - 22) ** 2) / 16)
    fixed = sitk.GetImageFromArray(values.astype(np.float32))
    fixed.SetSpacing((0.9, 1.2))
    fixed.SetOrigin((3, 5))
    transform = sitk.TranslationTransform(2, (2.0, -1.3))
    moving = sitk.Resample(fixed, fixed, transform, sitk.sitkLinear)
    return MedicalImage(fixed), MedicalImage(moving)


def test_fit_record_round_trips_saved_resampling_settings_and_voxels(tmp_path):
    registry = builtin_registry()
    fixed, moving = _registration_pair()
    fit = registry.create(
        "sitk.register_translation",
        parameters={"interpolation": "bspline", "outside_value": 11.0},
    )
    fitted = fit.execute({"fixed": fixed, "moving": moving})
    assert fit.state == "pass", fit.error
    record = fitted.outputs["transform_record"]
    assert record["fit"]["settings"]["interpolation"] == "bspline"
    assert (
        record["fit"]["diagnostics"]["initial_transform"]
        == fitted.outputs["info"]["initial_transform"]
    )
    assert record["matrix"] == fitted.outputs["transform"]
    path = tmp_path / "fit.json"
    writer = registry.create("sitk.save_transform", parameters={"path": str(path)})
    write = writer.execute({"record": record})
    assert writer.state == "pass", writer.error
    raw = path.read_bytes()
    assert writer.execute({"record": record}) is None
    assert path.read_bytes() == raw
    reader = registry.create(
        "sitk.load_transform",
        parameters={"path": str(path), "expected_sha256": write.outputs["info"]["sha256"]},
    )
    loaded = reader.execute({})
    assert reader.state == "pass", reader.error
    resampler = registry.create(
        "sitk.resample", parameters={"resampling_settings": "record", "interpolation": "nearest"}
    )
    replay = resampler.execute(
        {"reference": fixed, "image": moving, "transform": loaded.outputs["record"]}
    )
    assert resampler.state == "pass", resampler.error
    assert replay.outputs["info"]["interpolation"] == "bspline"
    assert replay.outputs["info"]["transform_revision"] == record["revision"]
    native = replay.outputs["image"].image
    assert same_geometry(native, fixed.image, tolerance=0)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(native), sitk.GetArrayFromImage(fitted.outputs["image"].image)
    )


def test_loader_rejects_edited_bytes_and_a_stale_revision(tmp_path):
    registry = builtin_registry()
    artifact = _EXAMPLE / "hippocampus_001.transform.json"
    loader = registry.create("sitk.load_transform", parameters={"path": str(artifact)})
    original = loader.execute({})
    assert loader.state == "pass", loader.error
    path = tmp_path / "edited-transform.json"
    record = original.outputs["record"]
    record["matrix"][0][-1] += 1.0
    path.write_text(json.dumps(record), encoding="utf-8")
    loader.parameters.update(path=str(path), expected_sha256=original.outputs["info"]["sha256"])
    assert loader.execute({}) is None
    assert "differs from expected bytes" in loader.error
    loader.parameters["expected_sha256"] = ""
    assert loader.execute({}) is None
    assert "revision does not match" in loader.error
    assert not loader.current_emissions


@pytest.mark.parametrize(("port", "text"), [("image", "moving grid"), ("reference", "fixed grid")])
def test_replay_rejects_a_different_physical_grid(port, text):
    registry = builtin_registry()
    fixed, moving = _registration_pair()
    fit = registry.create("sitk.register_translation")
    record = fit.execute({"fixed": fixed, "moving": moving}).outputs["transform_record"]
    inputs = {"image": moving, "reference": fixed, "transform": record}
    shifted = sitk.Image(inputs[port].image)
    shifted.SetOrigin((3.0, 5.1))
    inputs[port] = MedicalImage(shifted)
    resampler = registry.create("sitk.resample")
    assert resampler.execute(inputs) is None
    assert text in resampler.error
    assert not resampler.current_emissions


def test_medical_replay_copies_the_verified_asset_on_save_as(tmp_path):
    registry = builtin_registry()
    project = tmp_path / "replay.json"
    graph = Graph.load(_EXAMPLE / "hippocampus_001.json", registry)
    try:
        graph.save(project)
    finally:
        graph.close()
    artifact = "hippocampus_001.transform.json"
    assert (tmp_path / artifact).read_bytes() == (_EXAMPLE / artifact).read_bytes()
    graph = Graph.load(project, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        nodes = graph.processing_blocks()
        assert all(node.state == "pass" for node in nodes)
        assert not any(node.type_id.startswith("sitk.register_") for node in nodes)
        intensity = graph.blocks["replay_intensity"].last_result.outputs
        labels = graph.blocks["recover_labels"].last_result.outputs
        assert intensity["info"]["interpolation"] == "linear"
        assert labels["info"]["interpolation"] == "nearest"
        assert intensity["info"]["transform_revision"] == labels["info"]["transform_revision"]
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] > 0.97
    finally:
        graph.close()
