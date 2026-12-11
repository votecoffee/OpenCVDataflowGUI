import copy
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, packet_for
from opencv_dataflow.simpleitk_image import MedicalImage

sitk = pytest.importorskip("SimpleITK")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/tiled_mri"


def test_real_tiled_threshold_publishes_only_complete_native_volume(tmp_path):
    copied = tmp_path / "assembly.json"
    with ProjectSession.open(EXAMPLE / "tiled_mri_assembly.json") as original:
        original.save(copied)
    with ProjectSession.open(copied) as session:
        session.graph.set_run_profile("balanced")
        session.graph.filmstrip_enabled = True
        report = session.run(all_images=True)
        assert report["passed"] and report["stop_reason"] == "sources_exhausted"
        assert len(report["runs"]) == 8
        traversal_ids = set()
        for i, run in enumerate(report["runs"], 1):
            by_id = {item["id"]: item for item in run["blocks"]}
            reader = by_id["tiles"]["outputs"]["info"]
            assembly = by_id["assembled"]
            traversal_ids.add(reader["traversal_id"])
            assert assembly["outputs"]["info"]["received_tiles"] == i
            assert assembly["emitted"]["image"] == (i == 8)
            assert assembly["state"] == ("pass" if i == 8 else "waiting")
        assert len(traversal_ids) == 1

        result = session.graph.blocks["assembled"].last_result
        ticket = result.payloads["image"]["ticket"]
        assert ticket["source"] == "assembled"
        assert ticket["value"] == "proteas_baseline_tile_crop.mha#volume"
        assert ticket != session.graph.blocks["tiles"].last_result.outputs["ticket"]
        assert "medical_tile" not in result.payloads["image"]
        volume = result.outputs["image"].image
        source = sitk.ReadImage(str(EXAMPLE / "proteas_baseline_tile_crop.mha"))
        pixels = sitk.GetArrayFromImage(source)
        expected = np.where((pixels >= 300) & (pixels <= 1800), 255, 0).astype(np.uint8)
        assert np.count_nonzero(expected) == 16_808
        assert np.array_equal(sitk.GetArrayFromImage(volume), expected)
        assert volume.GetOrigin() == source.GetOrigin()
        assert volume.GetSpacing() == source.GetSpacing()
        assert volume.GetDirection() == source.GetDirection()
        rows = session.graph.filmstrip.snapshot()
        assert len(rows) == 9
        assert [row["ticket"]["value"] for row in rows[:8]] == [
            f"proteas_baseline_tile_crop.mha#tile={i}" for i in range(1, 9)
        ]
        assert all(row["filename"] == "proteas_baseline_tile_crop.mha" for row in rows[:8])
        assert all(row["source_thumbnail"] and row["override"] is None for row in rows[:8])
        assert rows[-1]["ticket"] == ticket and rows[-1]["override"].thumbnail
        assert session.graph.blocks["filmstrip"].last_result.outputs["image"].shape == (35, 47, 3)


def _core_packets(registry):
    reader = registry.create(
        "input.simpleitk_tiles",
        parameters={
            "path": str(EXAMPLE / "proteas_baseline_tile_crop.mha"),
            "tile_size_xyz": [24, 35, 11],
            "halo_xyz": [2, 0, 0],
        },
    )
    trim = registry.create("sitk.trim_tile")
    for _ in range(2):
        reader.execute({})
        trim.execute({"image": packet_for(reader.last_result, "image")})
        assert trim.state == "pass"
        yield packet_for(trim.last_result, "image")


def test_core_checks_keep_valid_entries_and_allow_out_of_order_resume():
    registry = builtin_registry()
    first, last = _core_packets(registry)
    assembler = registry.create("sitk.assemble_tiles")
    assembler.execute({"image": last})
    assert assembler.state == "waiting"
    assert assembler.last_result.outputs["image"] is NO_VALUE
    copy_worker = registry.create("sitk.assemble_tiles")
    copy_worker.copy_runtime_from(assembler)
    copy_worker.execute({"image": last})
    assert copy_worker.state == "error" and "Duplicate" in copy_worker.error

    bad_bounds = copy.deepcopy(first.payload)
    bad_bounds["medical_tile"]["core_start_xyz"][0] += 1
    copy_worker.execute({"image": ValuePacket(first.value, bad_bounds)})
    assert copy_worker.state == "error" and "bounds" in copy_worker.error
    misplaced = copy.deepcopy(first.value)
    misplaced.image.SetOrigin((0, 0, 0))
    copy_worker.execute({"image": ValuePacket(misplaced, first.payload)})
    assert copy_worker.state == "error" and "physical grid" in copy_worker.error
    other_type = MedicalImage(sitk.Cast(first.value.image, sitk.sitkFloat32))
    copy_worker.execute({"image": ValuePacket(other_type, first.payload)})
    assert copy_worker.state == "error" and "pixel type" in copy_worker.error

    copy_worker.execute({"image": first})
    assert copy_worker.state == "pass"
    assert copy_worker.last_result.outputs["info"]["complete"]
    assembler.execute({"image": first})
    assert assembler.state == "pass"
    assembler.execute({"image": first})
    assert assembler.state == "error" and "completed" in assembler.error


def test_traversal_restart_and_failure_from_earlier_tile_are_reported():
    registry = builtin_registry()
    first, last = _core_packets(registry)
    next_first, next_last = _core_packets(registry)
    assembler = registry.create("sitk.assemble_tiles")
    assembler.execute({"image": first})
    payload = copy.deepcopy(next_first.payload)
    payload["outcome"].update(
        passed=False,
        chain_passed=False,
        fail_reasons=[{"code": "review", "message": "Review core"}],
    )
    assembler.execute({"image": ValuePacket(next_first.value, payload)})
    assert assembler.state == "waiting"
    assert assembler.last_result.outputs["info"]["discarded_incomplete_cores"] == 1
    assembler.execute({"image": last})
    assert assembler.state == "error" and "superseded" in assembler.error
    assembler.execute({"image": next_last})
    assert assembler.state == "fail"
    assert assembler.last_result.outputs["info"]["complete"]
    assert assembler.last_result.fail_reasons == [{"code": "review", "message": "Review core"}]


def test_workspace_budget_preflights_complete_volume_from_first_core():
    registry = builtin_registry()
    first, _ = _core_packets(registry)
    payload = copy.deepcopy(first.payload)
    receipt = payload["medical_tile"]
    receipt["source"]["size_xyz"] = [256, 256, 256]
    receipt["tile_count"] = 11 * 8 * 24
    assembler = registry.create("sitk.assemble_tiles", parameters={"maximum_workspace_mib": 1})
    assembler.execute({"image": ValuePacket(first.value, payload)})
    assert assembler.state == "error" and "Maximum workspace MiB" in assembler.error
    assert not any(assembler.current_emissions.values())
