"""Exercise exact metadata, fingerprint checks and two-file recovery."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import simpleitk_sidecars
from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.calibration_revisions import digest
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import MedicalImage, image_metadata

sitk = pytest.importorskip("SimpleITK")
_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/metadata_sidecar"


def _medical_image():
    samples = np.arange(120, dtype=np.int16).reshape(4, 5, 6) - 44
    native = sitk.GetImageFromArray(samples)
    native.SetOrigin((2.123456789123, -7.823456789123, 11.012345678911))
    native.SetSpacing((0.712345678941, 1.360000000005, 3.123456789123))
    native.SetDirection((0.6, -0.8, 0, 0.8, 0.6, 0, 0, 0, 1))
    native.SetMetaData("inspection.note", "Traceability\nµm")
    native.SetMetaData("0020|000e", "2.25.9876543210")
    return MedicalImage(native)


def _tools(path):
    registry = builtin_registry()
    parameters = {"path": str(path)}
    return (
        registry.create("output.simpleitk", parameters={**parameters, "metadata_sidecar": True}),
        registry.create(
            "input.simpleitk", parameters={**parameters, "metadata_sidecar": "require"}
        ),
    )


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz", ".mha", ".nrrd"])
def test_medical_pair_restores_exact_geometry_tags_and_samples(tmp_path, suffix):
    path = tmp_path / ("image" + suffix)
    original = _medical_image()
    wanted = image_metadata(original.image)
    writer, reader = _tools(path)
    written = writer.execute({"image": original})
    assert writer.state == "pass", writer.error
    assert (
        written.outputs["info"]["sidecar"]["image_sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert image_metadata(original.image) == wanted

    result = reader.execute({})
    assert reader.state == "pass", reader.error
    image = result.outputs["image"].image
    assert result.outputs["info"]["sidecar"] == written.outputs["info"]["sidecar"]
    assert image_metadata(image) == wanted
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(original.image)
    )
    ordinary = builtin_registry().create("input.simpleitk", parameters={"path": str(path)})
    encoded = ordinary.execute({}).outputs["image"].image
    assert not encoded.HasMetaDataKey("inspection.note")
    if suffix.startswith(".nii"):
        assert encoded.GetOrigin() != original.image.GetOrigin()


def test_sidecar_rejects_edited_record_and_wrong_image_bytes(tmp_path):
    path = tmp_path / "image.nii"
    sidecar = tmp_path / "image.nii.sitk.json"
    writer, reader = _tools(path)
    assert writer.execute({"image": _medical_image()}) is not None
    original = sidecar.read_bytes()
    document = json.loads(original)
    document["metadata"]["tags"]["inspection.note"] = "edited"
    sidecar.write_text(json.dumps(document), encoding="utf-8")
    assert reader.execute({}) is None and "revision does not match" in reader.error
    sidecar.write_bytes(original)
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    assert reader.execute({}) is None and "SHA-256" in reader.error
    assert not reader.current_emissions


def test_interrupted_pair_resumes_identical_write_and_preserves_conflicts(tmp_path, monkeypatch):
    path = tmp_path / "recover.nii.gz"
    sidecar = tmp_path / "recover.nii.gz.sitk.json"
    writer, reader = _tools(path)
    original = _medical_image()
    actual_link = simpleitk_sidecars.os.link

    def interrupted_link(src, dest):
        if Path(dest) == path:
            raise OSError("interrupted before publishing image")
        return actual_link(src, dest)

    with monkeypatch.context() as patch:
        patch.setattr(simpleitk_sidecars.os, "link", interrupted_link)
        assert writer.execute({"image": original}) is None
        assert "interrupted" in writer.error
    receipt = sidecar.read_bytes()
    assert not path.exists()
    assert reader.execute({}) is None and "no published image" in reader.error
    changed = _medical_image()
    changed.image.SetMetaData("inspection.note", "conflicting retry")
    assert writer.execute({"image": changed}) is None and "different contents" in writer.error
    assert sidecar.read_bytes() == receipt and not path.exists()
    assert writer.execute({"image": original}) is not None, writer.error
    assert reader.execute({}) is not None, reader.error
    assert sidecar.read_bytes() == receipt
    before = path.read_bytes()
    assert writer.execute({"image": changed}) is None and "already exists" in writer.error
    assert sidecar.read_bytes() == receipt and path.read_bytes() == before


def test_verified_reader_refuses_detached_pixel_data(tmp_path):
    path = tmp_path / "detached.nrrd"
    sidecar = tmp_path / "detached.nrrd.sitk.json"
    payload = b"NRRD0005\ntype: short\ndimension: 3\nsizes: 6 5 4\ndata file: pixels.raw\n\n"
    path.write_bytes(payload)
    record = {
        "model": "simpleitk_file_metadata_v1",
        "image": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        "metadata": image_metadata(_medical_image().image),
    }
    record["revision"] = digest(record)
    sidecar.write_text(json.dumps(record), encoding="utf-8")
    _, reader = _tools(path)
    assert reader.execute({}) is None and "self-contained image pixels" in reader.error


def test_saved_mri_pair_replays_after_save_as(tmp_path):
    registry = builtin_registry()
    graph = Graph.load(_EXAMPLE / "verified_mri.json", registry)
    copied = tmp_path / "copied.json"
    try:
        graph.save(copied)
    finally:
        graph.close()
    graph = Graph.load(copied, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.set_run_profile("balanced")
        graph.filmstrip_enabled = True
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        restored = graph.blocks["restored_metadata"].last_result.outputs["metadata"]
        ordinary = graph.blocks["ordinary_metadata"].last_result.outputs["metadata"]
        assert "PROTEAS" in restored["tags"]["source_note"]
        assert "source_note" not in ordinary["tags"]
        read = graph.blocks["verified"].last_result.outputs["info"]
        assert read["size_xyz"] == [64, 56, 7] and read["sidecar"]["image_sha256"]
        exact = graph.blocks["verified"].last_result.outputs["image"].image
        native = graph.blocks["ordinary"].last_result.outputs["image"].image
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(exact), sitk.GetArrayViewFromImage(native)
        )
        result = graph.blocks["view"].last_result.outputs["preview"]
        rows = [row for row in graph.filmstrip.snapshot() if row["override"] is not None]
        assert result.shape == (56, 64, 3) and len(rows) == 1
        assert rows[0]["ticket"] == metadata(result)["ticket"]
    finally:
        graph.close()


def test_exported_project_writes_a_new_verified_pair_in_the_save_as_folder(tmp_path):
    registry = builtin_registry()
    graph = Graph.load(_EXAMPLE / "export_mri_pair.json", registry)
    project = tmp_path / "export.json"
    try:
        graph.save(project)
    finally:
        graph.close()

    graph = Graph.load(project, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        path = tmp_path / "restored-mri.nii.gz"
        sidecar = tmp_path / "restored-mri.nii.gz.sitk.json"
        original_bytes = (path.read_bytes(), sidecar.read_bytes())
        info = graph.blocks["write"].last_result.outputs["info"]["sidecar"]
        assert info["image_sha256"] == hashlib.sha256(original_bytes[0]).hexdigest()

        reader = registry.create(
            "input.simpleitk",
            parameters={
                "path": str(path),
                "metadata_sidecar": "require",
            },
        )
        read = reader.execute({})
        assert reader.state == "pass", reader.error
        expected = graph.blocks["source"].last_result.outputs["image"].image
        actual = read.outputs["image"].image
        assert image_metadata(actual) == image_metadata(expected)
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(actual), sitk.GetArrayViewFromImage(expected)
        )

        graph.run()
        assert graph.blocks["write"].state == "error"
        assert "already exists" in graph.blocks["write"].error
        assert (path.read_bytes(), sidecar.read_bytes()) == original_bytes
    finally:
        graph.close()
