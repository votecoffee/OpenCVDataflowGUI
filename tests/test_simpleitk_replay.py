import json
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE

sitk = pytest.importorskip("SimpleITK")
EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples/SimpleITK Tools/volume_replay/paired_mri_replay.json"
)


def test_public_medical_replay_save_as_and_run_all(tmp_path):
    copied = tmp_path / "replay.json"
    with ProjectSession.open(EXAMPLE) as session:
        session.save(copied)
    with ProjectSession.open(copied) as session:
        assert session.inspect()["validation"]["valid"]
        session.graph.set_run_profile("balanced")
        session.graph.filmstrip_enabled = True
        report = session.run(all_images=True)
        assert report["passed"] and report["stop_reason"] == "sources_exhausted"
        assert len(report["runs"]) == 2
        tickets = []
        for run, (filename, count, dice) in zip(
            report["runs"],
            [("baseline_flair.nii.gz", 6120, 1.0), ("followup_t1c.nii.gz", 2378, 0.0755471876)],
            strict=True,
        ):
            blocks = {block["id"]: block for block in run["blocks"]}
            outputs = blocks["cases"]["outputs"]
            tickets.append(outputs["ticket"])
            assert outputs["ticket"]["value"] == filename
            assert outputs["info"]["case_number"] == run["run"]
            assert outputs["info"]["images"]["image"]["size_xyz"] == [96, 84, 64]
            for key in ("primary_view", "reference_view", "overlap"):
                assert blocks[key]["state"] == "pass"
                assert (
                    blocks[key]["payloads"][("metrics" if key == "overlap" else "preview")][
                        "ticket"
                    ]
                    == outputs["ticket"]
                )
            panels = blocks["compare"]["outputs"]["layout"]["panels"]
            assert [panel["rect"] for panel in panels] == [[0, 0, 96, 84], [102, 0, 96, 84]]
            filmstrip = blocks["filmstrip"]
            assert filmstrip["state"] == "pass"
            assert filmstrip["payloads"]["image"]["ticket"] == outputs["ticket"]
            measured = blocks["overlap"]["outputs"]["metrics"]
            assert measured["predicted_voxels"] == count
            assert measured["reference_voxels"] == 6120
            assert measured["dice"] == pytest.approx(dice)
        assert tickets[0]["session"] != tickets[1]["session"]
        rows = session.graph.filmstrip.snapshot()
        assert len(rows) == len(tickets)
        assert all(row["override"] is not None for row in rows)
        assert [row["filename"] for row in rows] == [t["value"] for t in tickets]
        assert all(row["override"].detail for row in rows)
        assert not session.run(all_images=True)["runs"]


def _write_image(path, value, *, origin=(0, 0, 0), label=False):
    image = sitk.GetImageFromArray(np.full((5, 4, 3), value, np.uint8 if label else np.int16))
    image.SetOrigin(origin)
    sitk.WriteImage(image, str(path))


def test_bad_member_is_atomic_and_repeat_snapshots_case_order(tmp_path):
    _write_image(tmp_path / "image.nii.gz", 27)
    _write_image(tmp_path / "labels.nii.gz", 2, label=True)
    _write_image(tmp_path / "wrong_grid.nii.gz", 3, origin=(0, 0, 1), label=True)
    _write_image(tmp_path / "other.nii.gz", 31, origin=(4, 0, 0))
    _write_image(tmp_path / "other_labels.nii.gz", 4, origin=(4, 0, 0), label=True)
    manifest = tmp_path / "cases.json"
    cases = [
        {"image": "image.nii.gz", "labels": "labels.nii.gz"},
        {"image": "image.nii.gz", "labels": "wrong_grid.nii.gz", "ticket": "bad-grid"},
        {"image": "image.nii.gz", "labels": "missing.nii.gz", "ticket": "missing-label"},
        {
            "image": "image.nii.gz",
            "reference": "other.nii.gz",
            "reference_labels": "other_labels.nii.gz",
        },
    ]
    manifest.write_text(json.dumps({"version": 1, "cases": cases}), encoding="utf-8")
    registry = builtin_registry()
    graph = Graph()
    graph.filmstrip_enabled = True
    source = graph.add(registry.create("input.simpleitk_cases", parameters={"path": str(manifest)}))
    try:
        graph.run()
        first = source.last_result
        assert {name for name, packets in first.emissions.items() if packets} == {
            "image",
            "labels",
            "info",
            "ticket",
        }
        assert first.outputs["labels"].image[0, 0, 0] == 2
        assert graph.filmstrip.snapshot()[0]["source_thumbnail"]
        saved = source.snapshot_runtime()

        # A run snapshots case order; the next reset is allowed to reload edits.
        manifest.write_text('{"version": 1, "cases": []}', encoding="utf-8")
        for number, ticket in enumerate(("bad-grid", "missing-label"), 2):
            graph.run()
            failed = source.last_result
            assert source.state == "fail"
            assert failed.outputs["ticket"]["value"] == ticket
            assert failed.outputs["info"]["case_number"] == number
            assert failed.outputs["info"]["failed_member"] == "labels"
            assert failed.fail_reasons[0]["code"] == "medical_case_unreadable"
            assert {name for name, packets in failed.emissions.items() if packets} == {
                "info",
                "ticket",
            }
            assert all(
                failed.outputs[name] is NO_VALUE
                for name in ("image", "labels", "reference", "reference_labels")
            )
            assert not source.last_output_images
            assert not graph.sources_exhausted()
            row = graph.filmstrip.snapshot()[-1]
            assert row["ticket"]["value"] == ticket
            assert row["filename"] == "image.nii.gz" and not row["source_thumbnail"]
            assert row["state"] == "fail"

        graph.run()
        result = source.last_result
        assert source.state == "pass" and graph.sources_exhausted()
        assert result.outputs["image"].image.GetOrigin() == (0, 0, 0)
        assert result.outputs["reference"].image.GetOrigin() == (4, 0, 0)
        assert result.outputs["reference_labels"].image[0, 0, 0] == 4
        assert result.outputs["labels"] is NO_VALUE
        assert result.outputs["ticket"]["value"] == first.outputs["ticket"]["value"]
        assert result.outputs["ticket"]["session"] != first.outputs["ticket"]["session"]
        graph.run()
        assert not any(source.current_emissions.values())

        source.restore_runtime(saved)
        graph.run()
        assert source.last_result.outputs["ticket"]["value"] == "bad-grid"
        source.configure_replay("stop", rewind=True)
        graph.run()
        assert source.state == "error" and source.replay_stalled and graph.sources_exhausted()
        assert "version 1 manifest" in source.error

        manifest.write_text(json.dumps({"version": 1, "cases": [cases[0]]}), encoding="utf-8")
        source.configure_replay("loop")
        for _ in range(2):
            graph.run()
            assert source.last_result.outputs["info"]["case_number"] == 1
            assert not graph.sources_exhausted()
    finally:
        graph.close()
