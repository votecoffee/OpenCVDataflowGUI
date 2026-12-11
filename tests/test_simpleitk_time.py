import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

sitk = pytest.importorskip("SimpleITK")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/fmri_time_frames"


def test_public_fmri_selects_two_frames_and_preserves_time_and_spatial_grid(tmp_path):
    project = tmp_path / "bold_replay.json"
    with ProjectSession.open(EXAMPLE / "bold_time_replay.json") as original:
        original.save(project)
    file = EXAMPLE / "openneuro_bold_excerpt.mha"
    reference = sitk.ReadImage(str(file))
    samples = sitk.GetArrayViewFromImage(reference)
    with ProjectSession.open(project) as session:
        session.graph.set_run_profile("balanced")
        session.graph.filmstrip_enabled = True
        source = session.graph.blocks["frames"]
        frames = []
        for index, coordinate, pixel_sum in [(0, 24.0, 4_886_630), (2, 28.0, 4_899_270)]:
            session.graph.run()
            assert source.state == session.graph.blocks["review"].state == "pass"
            result = source.last_result
            frames.append(result.outputs["ticket"]["value"])
            info = result.outputs["info"]
            assert info["source_frame_index"] == index
            assert info["source"]["size_xyzt"] == [32, 24, 10, 4]
            assert info["time"]["coordinate"] == coordinate
            assert info["time"]["unit"] == "seconds" and info["streaming"]
            assert result.payloads["image"]["medical_time"] == info
            image = result.outputs["image"].image
            assert image.GetSize() == (32, 24, 10)
            assert image.GetOrigin() == pytest.approx((-47.93151855, 18.01921082, -66.65056610))
            assert image.GetSpacing() == (3.125, 3.125, 4)
            observed = sitk.GetArrayViewFromImage(image)
            np.testing.assert_array_equal(observed, samples[index])
            assert int(observed.sum()) == pixel_sum
            assert info["frame_bytes"] == observed.nbytes
            assert info["maximum_decoded_bytes_for_read"] == observed.nbytes
            assert info["maximum_decoded_bytes_for_traversal"] == observed.nbytes * 2
            assert (
                session.graph.blocks["filmstrip"].last_result.payloads["image"]["ticket"]
                == (result.outputs["ticket"])
            )
        assert frames == [
            "openneuro_bold_excerpt.mha#frame=0",
            "openneuro_bold_excerpt.mha#frame=2",
        ]
        rows = session.graph.filmstrip.snapshot()
        assert [row["ticket"]["value"] for row in rows] == frames
        assert all(row["filename"] == file.name and row["override"].thumbnail for row in rows)
        assert session.graph.sources_exhausted()
        source.configure_replay("loop")
        session.graph.run()
        assert source.last_result.outputs["info"]["source_frame_index"] == 0


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_nifti_fallback_normalizes_time_unit_and_preserves_samples(tmp_path, suffix):
    pixels = np.arange(3 * 5 * 6 * 7, dtype=np.int16).reshape(3, 5, 6, 7)
    image = sitk.GetImageFromArray(pixels, isVector=False)
    image.SetOrigin((2, 4, 7, 1250))
    image.SetSpacing((2, 0.5, 3, 250))
    path = tmp_path / f"time{suffix}"
    sitk.WriteImage(image, str(path), False)
    # NIfTI-1 xyzt_units is the byte at offset 123. Encode ms instead of the writer's seconds.
    packed = gzip.decompress(path.read_bytes()) if suffix.endswith(".gz") else path.read_bytes()
    raw = bytearray(packed)
    assert struct.unpack_from("<i", raw)[0] == 348
    raw[123] = (raw[123] & 7) | 16
    path.write_bytes(gzip.compress(raw) if suffix.endswith(".gz") else raw)

    registry = builtin_registry()
    reader = registry.create(
        "input.simpleitk_frames", parameters={"path": str(path), "first_frame": 2}
    )
    reader.execute({})
    assert reader.state == "pass"
    outputs = reader.last_result.outputs
    assert outputs["info"]["time"]["coordinate"] == pytest.approx(1.75)
    assert outputs["info"]["time"]["unit"] == "seconds"
    assert not outputs["info"]["streaming"]
    assert outputs["info"]["maximum_decoded_bytes_for_read"] == pixels.nbytes
    assert outputs["info"]["maximum_decoded_bytes_for_traversal"] == pixels.nbytes
    assert np.array_equal(sitk.GetArrayFromImage(outputs["image"].image), pixels[2])

    # Reinterpret the same fourth-axis metadata as hertz. It must fail before decoding a frame.
    raw[123] = (raw[123] & 7) | 32
    path.write_bytes(gzip.compress(raw) if suffix.endswith(".gz") else raw)
    reader.configure_replay("stop", rewind=True)
    reader.execute({})
    assert reader.state == "error" and "non-time unit" in reader.error


def test_metaimage_preserves_vector_components_and_reversed_time_direction(tmp_path):
    image = sitk.Image([4, 5, 6, 3], sitk.sitkVectorInt16, 3)
    image[1, 2, 3, 2] = (17, 31, 43)
    image.SetSpacing((1, 2, 3, 0.5))
    image.SetOrigin((2, 4, 7, 20))
    direction = np.diag([1.0, 1.0, 1.0, -1.0])
    image.SetDirection(direction.flatten().tolist())
    path = tmp_path / "vector.mha"
    sitk.WriteImage(image, str(path), False)

    reader = builtin_registry().create(
        "input.simpleitk_frames",
        parameters={
            "path": str(path),
            "first_frame": 2,
            "metaimage_time_unit": "seconds",
        },
    )
    reader.execute({})
    assert reader.state == "pass"
    outputs = reader.last_result.outputs
    frame = outputs["image"].image
    assert frame[1, 2, 3] == (17, 31, 43)
    assert frame.GetNumberOfComponentsPerPixel() == 3
    assert outputs["info"]["source"]["components"] == 3
    assert outputs["info"]["time"]["coordinate"] == 19.0
    assert outputs["info"]["time"]["direction"] == -1.0
    assert outputs["info"]["streaming"]

    # Make the XYZ position depend on time. An ordinary 3D frame would lose that transform.
    direction[0, 3] = 0.125
    image.SetDirection(direction.flatten().tolist())
    sitk.WriteImage(image, str(path), False)
    reader.configure_replay("stop", rewind=True)
    reader.execute({})
    assert reader.state == "error" and "separate from XYZ" in reader.error


def test_frame_range_and_nifti_decode_budgets_stall_before_output(tmp_path):
    path = tmp_path / "budget.nii"
    sitk.WriteImage(sitk.Image([128, 64, 16, 7], sitk.sitkInt16), str(path), False)
    reader = builtin_registry().create("input.simpleitk_frames", parameters={"path": str(path)})
    for controls, message in [
        ({"read_policy": "require_streaming"}, "does not support native frame streaming"),
        ({"maximum_decode_mib": 1}, "Maximum decode MiB"),
        ({"maximum_replay_mib": 2, "frame_count": 2}, "Maximum replay MiB"),
        ({"first_frame": 7}, "First frame must be at most 6"),
        ({"first_frame": 2, "frame_count": 3, "frame_stride": 3}, "extends past the source"),
    ]:
        reader.parameters = {**reader.defaults, "path": str(path), **controls}
        reader.configure_replay("stop", rewind=True)
        reader.execute({})
        assert reader.state == "error" and message in reader.error
        assert reader.replay_stalled and not any(reader.current_emissions.values())
