"""Qualify physical RGB stack assembly and budget checks for JPEG Baseline."""

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow import pydicom_jpeg
from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/Optional packages/pydicom/jpeg_baseline"
VOLUME = EXAMPLE / "color_swatches_volume.dcm"
NATIVE = EXAMPLE.parent / "native_rgb/native_planar_rgb_volume.dcm"
YBR422 = EXAMPLE.parent / "native_ycbcr/native_ybr422_volume.dcm"
RGB_LOSSLESS = EXAMPLE.parent / "jpeg_lossless_sv1/rgb_two_frame_jpeg_lossless_sv1.dcm"
KINDS = ("volume", "series", "concatenation")


def _source_frames(dataset):
    return list(pydicom.encaps.generate_frames(dataset.PixelData, number_of_frames=2))


def _reference(frames):
    return np.stack([
        cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR_RGB)
        for frame in reversed(frames)
    ])


def _write_parts(directory, dataset, frames, kind, *, mixed_colors=False, native_tail=None):
    for index, (frame_data, frame_group) in enumerate(
        zip(frames, dataset.PerFrameFunctionalGroupsSequence, strict=True)
    ):
        part = deepcopy(dataset)
        part.SOPInstanceUID = f"2.25.15883640405510678526880817853744626201{index}"
        if mixed_colors and index == 1:
            part.PhotometricInterpretation = "RGB"
        if kind == "series":
            part.SOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
            shared = part.SharedFunctionalGroupsSequence[0]
            part.PixelSpacing = shared.PixelMeasuresSequence[0].PixelSpacing
            part.ImageOrientationPatient = shared.PlaneOrientationSequence[0].ImageOrientationPatient
            part.ImagePositionPatient = frame_group.PlanePositionSequence[0].ImagePositionPatient
            del part.SharedFunctionalGroupsSequence
            del part.PerFrameFunctionalGroupsSequence
            del part.NumberOfFrames
        else:
            part.NumberOfFrames = 1
            part.PerFrameFunctionalGroupsSequence = [frame_group]
            part.ConcatenationUID = "2.25.158836404055106785268808178537446262012"
            part.SOPInstanceUIDOfConcatenationSource = dataset.SOPInstanceUID
            part.ConcatenationFrameOffsetNumber = index
            part.InConcatenationNumber = index + 1
            part.InConcatenationTotalNumber = 2
        if index == 1 and native_tail is not None:
            part.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
            part.PixelData = native_tail
            part["PixelData"].VR = "OB" if part.BitsAllocated == 8 else "OW"
        elif part.file_meta.TransferSyntaxUID.is_encapsulated:
            part.PixelData = pydicom.encaps.encapsulate([frame_data], fragments_per_frame=2)
        else:
            part.PixelData = frame_data
        pydicom.dcmwrite(directory / f"part_{index}.dcm", part, enforce_file_format=True)


def _run(directory, kind, dataset, frames, *, volume_limit=64, mixed_colors=False, native_tail=None):
    registry = builtin_registry()
    if kind == "volume":
        path = directory / "volume.dcm"
        dataset.PixelData = pydicom.encaps.encapsulate(frames, fragments_per_frame=2)
        pydicom.dcmwrite(path, dataset, enforce_file_format=True)
        parameters, inputs = {"path": str(path)}, {}
    else:
        _write_parts(
            directory, dataset, frames, kind, mixed_colors=mixed_colors, native_tail=native_tail,
        )
        parameters = {"directory": str(directory)}
        inventory = registry.create(
            "input.pydicom_inventory",
            parameters={**parameters, "series_uid": str(dataset.SeriesInstanceUID)},
        )
        selection = inventory.execute({}).outputs["selected"]
        assert inventory.state == "pass", inventory.error
        inputs = {"selected": selection}
    block = registry.create(
        f"input.pydicom_{kind}", parameters={**parameters, "maximum_volume_mib": volume_limit},
    )
    block.execute(inputs)
    return block


def _assert_stack(outputs, expected, *, source_color="YBR_FULL_422", sample_domain="decoded_rgb"):
    volume = outputs["image"].image
    depth, height, width, channels = expected.shape
    assert volume.GetNumberOfComponentsPerPixel() == 3
    assert channels == 3 and volume.GetSize() == (width, height, depth)
    assert volume.TransformIndexToPhysicalPoint((2, 4, 1)) == (41, -22, 14.5)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(volume), expected)
    info = outputs["info"]
    assert info["sample_domain"] == sample_domain
    assert info["source_photometric_interpretation"] == source_color
    assert info["decoded_photometric_interpretation"] == "RGB"
    assert info["grid"]["spacing_xyz"] == [0.5, 0.75, 2.5]
    assert [plane["z_index"] for plane in outputs["planes"]] == [0, 1]


def test_saved_rgb_volume_replays_in_physical_order_after_save_as(tmp_path):
    saved = tmp_path / "review.json"
    with ProjectSession.open(EXAMPLE / "review_color_jpeg_baseline_volume.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        expected = _reference(_source_frames(pydicom.dcmread(VOLUME)))
        _assert_stack(outputs, expected)
        assert [p["frame_number"] for p in outputs["planes"]] == [2, 1]
        review = session.graph.blocks["review"].last_result.outputs
        assert review["image"].color_format == "rgb"
        np.testing.assert_array_equal(review["image"], expected[0])
        assert review["metadata"]["image"]["origin_xyz"] == [40, -25, 12]


@pytest.mark.parametrize("kind", ["series", "concatenation"])
def test_color_parts_reassemble_in_physical_order(tmp_path, kind):
    dataset = pydicom.dcmread(VOLUME)
    frames = _source_frames(dataset)
    block = _run(tmp_path, kind, dataset, frames)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    _assert_stack(outputs, _reference(frames))
    assert [p["filename"] for p in outputs["planes"]] == ["part_1.dcm", "part_0.dcm"]
    if kind == "concatenation":
        assert [p["concatenation_frame_number"] for p in outputs["planes"]] == [2, 1]


@pytest.mark.parametrize("kind", ["series", "concatenation"])
@pytest.mark.parametrize("dtype", ["u1", "<u2"])
def test_native_planar_color_parts_preserve_original_samples(tmp_path, kind, dtype):
    path = NATIVE if dtype == "u1" else NATIVE.with_name("native_planar_rgb16_volume.dcm")
    dataset = pydicom.dcmread(path)
    width = dataset.Rows * dataset.Columns * dataset.SamplesPerPixel * (dataset.BitsAllocated // 8)
    frames = [dataset.PixelData[:width], dataset.PixelData[width:]]
    block = _run(tmp_path, kind, dataset, frames)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    source = np.frombuffer(dataset.PixelData, dtype=dtype).reshape(2, 3, 51, 75)
    _assert_stack(
        outputs, source[::-1].transpose(0, 2, 3, 1), source_color="RGB", sample_domain="stored",
    )
    assert outputs["info"]["source_planar_configuration"] == 1
    assert outputs["info"]["source_bits_stored"] == dataset.BitsStored
    assert [p["filename"] for p in outputs["planes"]] == ["part_1.dcm", "part_0.dcm"]


@pytest.mark.parametrize("kind", ["series", "concatenation"])
def test_native_ybr422_parts_convert_to_rgb_in_patient_order(tmp_path, kind):
    dataset = pydicom.dcmread(YBR422)
    width = dataset.Rows * dataset.Columns * 2
    frames = [dataset.PixelData[:width], dataset.PixelData[width:]]
    block = _run(tmp_path, kind, dataset, frames)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    _assert_stack(outputs, dataset.pixel_array[::-1])
    assert outputs["info"]["source_planar_configuration"] == 0
    assert [p["filename"] for p in outputs["planes"]] == ["part_1.dcm", "part_0.dcm"]


@pytest.mark.parametrize("kind", ["series", "concatenation"])
@pytest.mark.parametrize(
    ("encoded", "plain"),
    [
        (RGB_LOSSLESS, NATIVE),
        (
            RGB_LOSSLESS.with_name("rgb16_two_frame_jpeg_lossless.dcm"),
            NATIVE.with_name("native_planar_rgb16_volume.dcm"),
        ),
    ],
)
def test_lossless_rgb_and_native_rgb_parts_have_matching_stored_layouts(
    tmp_path, kind, encoded, plain,
):
    dataset = pydicom.dcmread(encoded)
    native = pydicom.pixels.pixel_array(plain, raw=True)
    block = _run(tmp_path, kind, dataset, _source_frames(dataset), native_tail=native[1].tobytes())
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    _assert_stack(outputs, native[::-1], source_color="RGB", sample_domain="stored")
    assert [p["transfer_syntax_uid"] for p in outputs["planes"]] == [
        pydicom.uid.ExplicitVRLittleEndian, dataset.file_meta.TransferSyntaxUID,
    ]


@pytest.mark.parametrize("kind", KINDS)
def test_decoded_budget_counts_all_color_samples_before_decoding(tmp_path, monkeypatch, kind):
    def unexpected(*args):
        pytest.fail("A color stack over the decoded limit reached Pillow")

    monkeypatch.setattr(pydicom_jpeg, "_read_rgb", unexpected)
    dataset = pydicom.dcmread(VOLUME)
    dataset.Rows, dataset.Columns = 512, 512
    block = _run(tmp_path, kind, dataset, _source_frames(dataset), volume_limit=1)
    assert block.state == "error" and "exceeds Maximum volume MiB" in block.error
    assert not block.current_emissions


@pytest.mark.parametrize("kind", ["series", "concatenation"])
def test_mixed_color_encodings_stop_before_decoding(tmp_path, monkeypatch, kind):
    def unexpected(*args):
        pytest.fail("A mixed color stack reached Pillow")

    monkeypatch.setattr(pydicom_jpeg, "_read_rgb", unexpected)
    dataset = pydicom.dcmread(VOLUME)
    block = _run(tmp_path, kind, dataset, _source_frames(dataset), mixed_colors=True)
    assert block.state == "error" and "sample layouts" in block.error
    assert not block.current_emissions


@pytest.mark.parametrize("kind", KINDS)
def test_invalid_color_frame_emits_no_partial_stack(tmp_path, kind):
    dataset = pydicom.dcmread(VOLUME)
    frames = _source_frames(dataset)
    frames[0] = bytes(len(frames[0]))
    block = _run(tmp_path, kind, dataset, frames)
    assert block.state == "error" and "start-of-image marker" in block.error
    assert not block.current_emissions
