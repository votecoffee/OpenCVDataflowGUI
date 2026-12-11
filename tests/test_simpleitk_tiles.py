from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

sitk = pytest.importorskip("SimpleITK")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"


def test_mri_tiles_reassemble_exact_core_and_keep_the_halo_and_physical_grid(tmp_path):
    project = EXAMPLES / "tiled_mri/tiled_mri_replay.json"
    source = sitk.ReadImage(str(EXAMPLES / "proteas_benchmark/data/baseline_t1c.nii.gz"))
    reference = sitk.RegionOfInterest(source, [47, 35, 11], [24, 16, 24])
    samples = sitk.GetArrayFromImage(reference)
    combined = np.empty_like(samples)
    coverage = np.zeros_like(samples, dtype=np.uint8)
    copied = tmp_path / "mri.json"
    with ProjectSession.open(project) as original:
        original.save(copied)

    with ProjectSession.open(copied) as session:
        tiles = session.graph.blocks["tiles"]
        tickets = []
        decoded_bytes = 0
        for index in range(8):
            session.graph.run()
            assert tiles.state == session.graph.blocks["review"].state == "pass"
            result = tiles.last_result
            document = result.outputs["info"]
            image = result.outputs["image"].image
            pixels = sitk.GetArrayFromImage(image)
            assert result.payloads["image"]["medical_tile"] == document
            assert image.GetPixelID() == reference.GetPixelID()
            assert image.GetOrigin() == pytest.approx(
                reference.TransformIndexToPhysicalPoint(document["read_start_xyz"])
            )
            assert image.GetSpacing() == reference.GetSpacing()
            assert image.GetDirection() == reference.GetDirection()
            assert document["tile_number"] == index + 1 and document["tile_count"] == 8
            read = _zyx(document["read_start_xyz"], document["read_size_xyz"])
            assert np.array_equal(pixels, samples[read])
            core = _zyx(document["core_start_xyz"], document["core_size_xyz"])
            inner = _zyx(document["core_offset_in_tile_xyz"], document["core_size_xyz"])
            combined[core] = pixels[inner]
            coverage[core] += 1
            decoded_bytes += document["decoded_bytes"]
            tickets.append(result.outputs["ticket"]["value"])
        assert decoded_bytes == document["replay_decoded_bytes"] == 51_714
        assert tickets == [f"proteas_baseline_tile_crop.mha#tile={i}" for i in range(1, 9)]
        assert np.all(coverage == 1)
        assert np.array_equal(combined, samples)
        assert session.graph.sources_exhausted() and not session.run(all_images=True)["runs"]


def _zyx(start, size):
    return tuple(
        slice(offset, offset + length) for offset, length in zip(reversed(start), reversed(size))
    )


def test_vector_samples_and_rotated_grid_survive_native_subregion_read(tmp_path):
    data = np.arange(3 * 5 * 7 * 3, dtype=np.int16).reshape(3, 5, 7, 3)
    image = sitk.GetImageFromArray(data, isVector=True)
    image.SetSpacing((1.25, 0.5, 2))
    image.SetOrigin((7, 11, 13))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    path = tmp_path / "vector.mha"
    sitk.WriteImage(image, str(path), False)
    with ProjectSession() as session:
        tiles = session.graph.add(
            session.registry.create(
                "input.simpleitk_tiles",
                parameters={
                    "path": str(path),
                    "tile_size_xyz": [4, 5, 3],
                    "halo_xyz": [1, 0, 0],
                },
            )
        )
        session.graph.run()
        session.graph.run()
        assert tiles.state == "pass"
        info = tiles.last_result.outputs["info"]
        output = tiles.last_result.outputs["image"].image
        assert info["core_offset_in_tile_xyz"] == [1, 0, 0]
        assert info["read_start_xyz"] == [3, 0, 0]
        assert output.GetOrigin() == image.TransformIndexToPhysicalPoint([3, 0, 0])
        assert output.GetDirection() == image.GetDirection()
        assert output.GetNumberOfComponentsPerPixel() == 3
        assert np.array_equal(sitk.GetArrayFromImage(output), data[:, :, 3:, :])
        assert session.graph.sources_exhausted()


def test_sparse_large_volume_streams_a_tile_and_checks_budgets_before_decoding(tmp_path):
    path = tmp_path / "large.mha"
    header = (
        b"ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
        b"CompressedData = False\n"
        b"Offset = 3 5 7\nElementSpacing = 1 2 3\nDimSize = 16384 1024 2\n"
        b"ElementType = MET_USHORT\nElementDataFile = LOCAL\n"
    )
    with path.open("wb") as file:
        file.write(header)
        file.write((419).to_bytes(2, "little"))
        file.truncate(len(header) + 16384 * 1024 * 2 * 2)
    registry = builtin_registry()
    ordinary = registry.create("input.simpleitk", parameters={"path": str(path)})
    ordinary.execute({})
    assert ordinary.state == "error" and "32M samples" in ordinary.error

    defaults = {"path": str(path), "tile_size_xyz": [4096, 64, 1], "maximum_tile_mib": 1}
    with ProjectSession(registry) as session:
        graph = session.graph
        tiles = graph.add(registry.create("input.simpleitk_tiles", parameters=defaults))
        graph.run()
        assert tiles.state == "pass"
        assert tiles.last_result.outputs["image"].image[0, 0, 0] == 419
        info = tiles.last_result.outputs["info"]
        assert info["decoded_bytes"] == 524_288
        assert info["replay_decoded_bytes"] == 64 * 1024**2
        assert info["source"]["size_xyz"] == [16384, 1024, 2]
        assert info["tile_count"] == 128

        with path.open("ab") as file:
            file.write(b"changed")
        graph.run()
        assert tiles.replay_stalled and tiles.state == "error"
        assert "changed during replay" in tiles.error
        assert not any(tiles.current_emissions.values())

        for controls, error in [
            ({"maximum_tiles": 127}, "above Maximum tiles"),
            ({"tile_size_xyz": [8192, 128, 1]}, "exceeds Maximum tile MiB"),
            ({"maximum_replay_mib": 1}, "exceed Maximum replay MiB"),
        ]:
            tiles.parameters = {**tiles.defaults, **defaults, **controls}
            tiles.configure_replay("stop", rewind=True)
            graph.run()
            assert tiles.replay_stalled and not any(tiles.current_emissions.values())
            assert error in tiles.error


@pytest.mark.parametrize("kind", ["compressed", "detached", "truncated"])
def test_unsupported_metaimage_storage_stops_without_tickets(tmp_path, kind):
    path = tmp_path / "invalid.mha"
    if kind == "detached":
        path.write_bytes(b"BinaryData = True\nElementDataFile = elsewhere.raw\n")
    else:
        sitk.WriteImage(sitk.Image((5, 7, 3), sitk.sitkUInt16), str(path), kind == "compressed")
        if kind == "truncated":
            path.write_bytes(path.read_bytes()[:-2])
    with ProjectSession() as session:
        tiles = session.graph.add(
            session.registry.create("input.simpleitk_tiles", parameters={"path": str(path)})
        )
        session.graph.run()
        assert tiles.replay_stalled and tiles.state == "error"
        expected = "shorter" if kind == "truncated" else "uncompressed inline"
        assert expected in tiles.error
        assert not any(tiles.current_emissions.values())
