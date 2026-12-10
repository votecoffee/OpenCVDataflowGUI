"""Verify native DICOM YCbCr conversion and row-aligned 4:2:2 storage."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/Optional packages/pydicom/native_ycbcr"
VOLUME = EXAMPLE / "native_ybr422_volume.dcm"


def _rgb_reference(y, cb, cr):
    # Invert the full-range DICOM YCbCr matrix independently of pydicom.
    y, cb, cr = (np.asarray(channel, dtype=np.float64) for channel in (y, cb, cr))
    cb -= 128
    cr -= 128
    channels = np.stack(
        (y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb), axis=-1,
    )
    return np.floor(channels + 0.5).clip(0, 255).astype(np.uint8)


def _pair_reference(packed):
    y = packed[..., :2].reshape(*packed.shape[:-2], packed.shape[-2] * 2)
    return _rgb_reference(y, np.repeat(packed[..., 2], 2, axis=-1),
                          np.repeat(packed[..., 3], 2, axis=-1))


def _read(path, **settings):
    block = builtin_registry().create("input.pydicom_frame", parameters={"path": str(path), **settings})
    block.execute({})
    return block


def test_saved_native_ybr422_volume_replays_with_correct_chroma_and_grid(tmp_path):
    target = tmp_path / "review.json"
    with ProjectSession.open(EXAMPLE / "review_native_ybr422_volume.json") as session:
        session.save(target)
    with ProjectSession.open(target) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        chart = session.graph.blocks["review"].last_result.outputs["image"]
        dataset = pydicom.dcmread(VOLUME)
        packed = np.frombuffer(dataset.PixelData, dtype=np.uint8).reshape(2, 51, 38, 4)
        expected = _pair_reference(packed[::-1])
        actual = sitk.GetArrayFromImage(outputs["image"].image)
        np.testing.assert_allclose(actual, expected, atol=1, rtol=0)
        np.testing.assert_array_equal(chart, actual[0])
        assert chart.color_format == "rgb"
        assert outputs["info"]["grid"]["origin_xyz"] == [40, -25, 12]
        assert outputs["info"]["grid"]["spacing_xyz"] == [0.5, 0.75, 2.5]
        assert outputs["info"]["source_photometric_interpretation"] == "YBR_FULL_422"
        assert outputs["info"]["sample_domain"] == "decoded_rgb"
        assert [plane["frame_number"] for plane in outputs["planes"]] == [2, 1]


@pytest.mark.parametrize(
    ("photometric", "planar", "syntax", "vr"),
    [
        ("YBR_FULL", 0, pydicom.uid.ExplicitVRLittleEndian, "OB"),
        ("YBR_FULL", 1, pydicom.uid.ExplicitVRBigEndian, "OW"),
        ("YBR_FULL_422", 0, pydicom.uid.ImplicitVRLittleEndian, "OW"),
        ("YBR_FULL_422", 0, pydicom.uid.ExplicitVRBigEndian, "OW"),
    ],
)
def test_selected_ycbcr_uses_source_channel_layout(tmp_path, photometric, planar, syntax, vr):
    dataset = pydicom.dcmread(VOLUME)
    dataset.PhotometricInterpretation = photometric
    dataset.PlanarConfiguration = planar
    dataset.file_meta.TransferSyntaxUID = syntax
    if photometric == "YBR_FULL":
        dataset.Rows, dataset.Columns = 1, 3
        samples = np.array([[[[34, 140, 111], [81, 90, 240], [155, 128, 128]]],
                            [[[141, 161, 18], [26, 245, 86], [44, 210, 41]]]], dtype=np.uint8)
        expected = _rgb_reference(*np.moveaxis(samples, -1, 0))
        raw = (samples.transpose(0, 3, 1, 2) if planar else samples).tobytes()
    else:
        dataset.Rows, dataset.Columns = 2, 4
        pairs = np.array([[[73, 83, 131, 34], [16, 66, 155, 110]],
                          [[67, 68, 96, 233], [20, 81, 166, 17]]], dtype=np.uint8)
        packed = np.stack((pairs, pairs[::-1, ::-1]))
        expected = _pair_reference(packed)
        raw = packed.tobytes()
    if syntax == pydicom.uid.ExplicitVRBigEndian and vr == "OW":
        raw = np.frombuffer(raw, dtype="<u2").byteswap().tobytes()
    dataset.PixelData = raw
    dataset["PixelData"].VR = vr
    path = tmp_path / "native_ycbcr.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _read(path, frame_number=2)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    np.testing.assert_allclose(sitk.GetArrayFromImage(outputs["image"].image)[0],
                               expected[1], atol=1, rtol=0)
    assert outputs["frame"]["source_photometric_interpretation"] == photometric
    assert outputs["frame"]["decoded_photometric_interpretation"] == "RGB"
    assert outputs["frame"]["source_planar_configuration"] == planar


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("odd_columns", "requires even Columns"),
        ("wrong_planar", "Planar Configuration 0"),
        ("word_samples", "YCbCr requires unsigned 8-bit"),
        ("unsubsampled_length", "does not match the declared frame layout"),
        ("expanded_budget", "exceeds Maximum frame MiB"),
    ],
)
def test_native_ybr422_rejects_bad_layout_before_decoding(tmp_path, monkeypatch, defect, message):
    def unexpected(*args):
        pytest.fail("Invalid native YCbCr reached the pixel decoder")

    monkeypatch.setattr(pydicom.pixels, "get_decoder", unexpected)
    dataset = pydicom.dcmread(VOLUME)
    if defect == "odd_columns":
        dataset.Columns -= 1
    elif defect == "wrong_planar":
        dataset.PlanarConfiguration = 1
    elif defect == "word_samples":
        dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 16, 12, 11
    elif defect == "unsubsampled_length":
        dataset.PixelData = bytes(2 * dataset.Rows * dataset.Columns * 3)
    else:
        dataset.Rows, dataset.Columns = 512, 768
    path = tmp_path / "invalid.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _read(path, maximum_frame_mib=1)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions
