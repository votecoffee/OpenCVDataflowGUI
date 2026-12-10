"""Qualify physical DICOM volume assembly and rejection of mixed stacks."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import pydicom_compressed, pydicom_volume
from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import NO_VALUE

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
EXCERPT = EXAMPLE / "p40_two_frame_excerpt.dcm"
ORIGIN = np.array([15.0, -9.0, 40.0])
X = np.array([0.0, 1.0, 0.0])
Y = np.array([-0.6, 0.0, 0.8])
Z = np.cross(X, Y)
SOURCE_ORDER = (2, 0, 1)


def _volume(path, **settings):
    block = builtin_registry().create(
        "input.pydicom_volume", parameters={"path": str(path), **settings}
    )
    block.execute({})
    return block


def _oblique(path, defect=None):
    from pydicom.dataset import Dataset

    dataset = pydicom.dcmread(EXCERPT)
    dataset.Rows, dataset.Columns, dataset.NumberOfFrames = 2, 3, 3
    dataset.BitsStored, dataset.HighBit = 12, 11
    shared = dataset.SharedFunctionalGroupsSequence[0]
    shared.PlaneOrientationSequence[0].ImageOrientationPatient = [*X, *Y]
    shared.PixelMeasuresSequence[0].PixelSpacing = [0.7, 0.4]
    shared.PixelMeasuresSequence[0].SpacingBetweenSlices = 1
    if "PixelValueTransformationSequence" in shared:
        del shared.PixelValueTransformationSequence

    dimensions = []
    for pointer in (0x00209056, 0x00209128, 0x00209057):
        definition = Dataset()
        definition.DimensionIndexPointer = pointer
        definition.FunctionalGroupPointer = 0x00209111
        dimensions.append(definition)
    dataset.DimensionIndexSequence = dimensions
    pixel_grid = np.arange(6, dtype=np.int16).reshape(2, 3)
    slices = [pixel_grid + plane * 100 - 400 for plane in range(3)]
    frames = []
    template = dataset.PerFrameFunctionalGroupsSequence[0]
    for plane in SOURCE_ORDER:
        frame = deepcopy(template)
        position = ORIGIN + Z * 2.5 * plane
        if plane == 1:
            if defect == "duplicate":
                position -= Z * 2.5
            elif defect == "gap":
                position += Z * 0.25
            elif defect == "drift":
                position += X * 0.2
        frame.PlanePositionSequence[0].ImagePositionPatient = position.tolist()
        content = frame.FrameContentSequence[0]
        content.StackID = "1" if plane != 1 or defect != "stack" else "2"
        content.TemporalPositionIndex = 1 if plane != 1 or defect != "time" else 2
        content.InStackPositionNumber = plane + 1
        content.DimensionIndexValues = [1, 1, plane + 1]
        if defect == "other_dimension" and plane == 1:
            content.DimensionIndexValues[0] = 2
        if defect == "missing_index" and plane == 1:
            del content.DimensionIndexValues
        rescale = Dataset()
        rescale.RescaleSlope = plane + 1
        rescale.RescaleIntercept = -1024
        frame.PixelValueTransformationSequence = [rescale]
        frames.append(frame)

    if defect == "orientation":
        for frame in frames:
            frame.PlaneOrientationSequence = deepcopy(shared.PlaneOrientationSequence)
        frames[1].PlaneOrientationSequence[0].ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        del shared.PlaneOrientationSequence
    if defect == "time_offset":
        for index, frame in enumerate(frames):
            offset = Dataset()
            offset.TemporalPositionTimeOffset = index
            frame.TemporalPositionSequence = [offset]
    dataset.PerFrameFunctionalGroupsSequence = frames
    dataset.PixelData = np.stack([slices[plane] for plane in SOURCE_ORDER]).astype("<i2").tobytes()
    if defect == "size":
        dataset.Rows, dataset.Columns = 512, 512
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    return np.stack(slices)


@pytest.mark.parametrize("encoding", ["native", "rle"])
def test_oblique_volume_reorders_pixels_and_preserves_geometry_and_metadata(tmp_path, encoding):
    path = tmp_path / "oblique.dcm"
    expected = _oblique(path)
    if encoding == "rle":
        dataset = pydicom.dcmread(path)
        dataset.compress(
            pydicom.uid.RLELossless, encoding_plugin="pydicom", encapsulate_ext=True,
            generate_instance_uid=False,
        )
        pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _volume(path)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    value = outputs["image"]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(value.image), expected)
    assert value.image.GetSpacing() == pytest.approx((0.4, 0.7, 2.5))
    assert value.image.GetOrigin() == tuple(ORIGIN)
    physical = ORIGIN + 2 * 0.4 * X + 0.7 * Y + 2 * 2.5 * Z
    assert value.image.TransformIndexToPhysicalPoint((2, 1, 2)) == pytest.approx(physical)
    assert [plane["frame_number"] for plane in outputs["planes"]] == [2, 3, 1]
    assert [plane["attributes"]["RescaleSlope"] for plane in outputs["planes"]] == [1, 2, 3]
    assert all(plane["attributes"]["SpacingBetweenSlices"] == 1 for plane in outputs["planes"])
    assert outputs["info"]["sample_domain"] == "stored"
    assert outputs["info"]["z_spacing_source"] == "ImagePositionPatient"
    assert value.metadata["medical_dicom_volume"] == outputs["info"]


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("duplicate", "duplicate slice positions"),
        ("gap", "irregular slice spacing"),
        ("drift", "drifting origins"),
        ("orientation", "mixed plane orientations"),
        ("stack", "inconsistent StackID"),
        ("time", "inconsistent TemporalPositionIndex"),
        ("time_offset", "inconsistent TemporalPositionTimeOffset"),
        ("other_dimension", "varying nonspatial dimension indices"),
        ("missing_index", "dimension indices do not match"),
        ("size", "exceeds Maximum volume MiB"),
    ],
)
def test_invalid_spatial_or_dimensional_stacks_never_emit_volume(tmp_path, defect, message):
    path = tmp_path / "invalid.dcm"
    _oblique(path, defect)
    block = _volume(path, maximum_volume_mib=1)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


@pytest.mark.parametrize("project", ["assemble_volume.json", "assemble_rle_volume.json"])
def test_saved_proteas_volume_matches_native_samples_and_replays_after_save_as(tmp_path, project):
    copy = tmp_path / "volume_review.json"
    with ProjectSession.open(EXAMPLE / project) as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        syntax = (pydicom.uid.RLELossless if project == "assemble_rle_volume.json"
                  else pydicom.uid.ExplicitVRLittleEndian)
        assert outputs["header"]["transfer_syntax"]["uid"] == syntax
        assert outputs["info"]["grid"]["size_xyz"] == [64, 56, 2]
        assert outputs["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        expected = pydicom.pixels.pixel_array(EXCERPT, raw=True)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
        review = session.graph.blocks["review"]
        assert review.state == "pass" and np.ptp(review.last_result.outputs["preview"]) > 0


@pytest.mark.parametrize(
    ("sizes", "settings", "message"),
    [
        ((1_048_578, 66), {"maximum_encoded_frame_mib": 1}, "Maximum encoded frame MiB"),
        ((614_400, 614_400), {"maximum_encoded_volume_mib": 1}, "Maximum encoded volume MiB"),
    ],
)
def test_rle_budgets_are_checked_before_fragment_payloads_are_read(
    tmp_path, monkeypatch, sizes, settings, message,
):
    def unexpected(*args, **kwargs):
        pytest.fail("RLE payload was read before the byte limits were checked")

    monkeypatch.setattr(pydicom_volume, "read_compressed_frame", unexpected)
    dataset = pydicom.dcmread(EXCERPT)
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.RLELossless
    dataset.PixelData = pydicom.encaps.encapsulate([bytes(size) for size in sizes])
    dataset["PixelData"].VR = "OB"
    path = tmp_path / "too_big.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _volume(path, **settings)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_malformed_later_rle_frame_never_emits_a_partial_volume(tmp_path, monkeypatch):
    dataset = pydicom.dcmread(EXAMPLE / "p40_two_frame_rle.dcm")
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    # Replace the first run in the second fragment with a 128-byte run in a 64-pixel row.
    broken = second[:64] + bytes([129, second[65]]) + second[66:]
    dataset.PixelData = pydicom.encaps.encapsulate([first, broken])
    path = tmp_path / "late_error.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)

    sizes = []
    decode = pydicom_compressed.decode_rle_frame

    def observe(fragment, options):
        sizes.append(len(fragment))
        return decode(fragment, options)

    monkeypatch.setattr(pydicom_compressed, "decode_rle_frame", observe)
    block = _volume(path)
    assert sizes == [len(first)]
    assert block.state == "error" and "row width" in block.error
    assert not block.current_emissions


def test_rle_volume_can_cancel_between_frames_without_emitting_a_volume(monkeypatch):
    completed = []
    decode = pydicom_volume.read_compressed_frame

    def observe(stream, syntax, items, options):
        result = decode(stream, syntax, items, options)
        completed.append(result.shape)
        return result

    monkeypatch.setattr(pydicom_volume, "read_compressed_frame", observe)
    block = builtin_registry().create(
        "input.pydicom_volume", parameters={"path": str(EXAMPLE / "p40_two_frame_rle.dcm")},
    )
    result = block.execute({}, cancelled=lambda: bool(completed))
    assert completed == [(56, 64)] and block.state == "waiting"
    assert all(result.outputs[key] is NO_VALUE for key in ("image", "header", "info", "planes"))
