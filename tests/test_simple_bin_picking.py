"""Saved-project replay and one-publication teaching for the optional suction tool."""

import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

pytest.importorskip("opencv_simple_bin_picking.dataflow")
from opencv_simple_bin_picking.persistence import load_recipe
from opencv_simple_bin_picking.qt_training import BinPickingDialog

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Block, Port, Result
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.plugin_dialog import PluginDialogContext
from opencv_dataflow.pointclouds import PointCloud
from opencv_dataflow.simple_plugin_inputs import RecordedJawExample

ROOT = Path(__file__).resolve().parents[1] / "examples/Simple Plugins/bin_picking"
TLESS_CASES = {
    3: "dev/real_tless/frame000003",
    13: "suction_tless",
    24: "dev/real_tless/frame000024",
}
CASES = [
    "suction_generated",
    *(f"dev/generated/{name}" for name in ("empty", "missing", "holes", "narrow_bin")),
    *TLESS_CASES.values(),
]


def test_recorded_jaw_source_preserves_optional_label_grid(tmp_path):
    depth = np.full((7, 9), .5, np.float32)
    labels = np.arange(depth.size, dtype=np.uint16).reshape(depth.shape)
    np.save(tmp_path / "depth.npy", depth)
    np.save(tmp_path / "labels.npy", labels)
    (tmp_path / "records.json").write_text(json.dumps(dict(
        capture_id="recorded", part_instances=[], camera={"frame": "camera"},
    )), encoding="utf-8")
    source = RecordedJawExample(parameters=dict(depth_path="depth.npy", records_path="records.json"))
    source.project_dir = tmp_path
    assert "instances" not in source.exposed_outputs
    assert source.execute({}).outputs["instances"] is NO_VALUE

    source.exposed_outputs += ["instances"]
    source.parameters["labels_path"] = "labels.npy"
    paired = source.execute({})
    np.testing.assert_array_equal(paired.outputs["instances"], labels)
    assert paired.payloads["instances"]["spatial"] == paired.payloads["depth"]["spatial"]

    np.save(tmp_path / "labels.npy", labels[:5])
    assert source.execute({}) is None and "match the depth grid" in source.error


@pytest.mark.local_examples
@pytest.mark.parametrize("relative", CASES)
def test_saved_projects_replay_numeric_evidence_and_native_cloud(relative):
    registry = builtin_registry()
    assert "3d.simple_bin_picking" not in registry.types
    with ProjectSession.open(ROOT / relative / "project.json", registry) as session:
        assert session.inspect()["validation"]["valid"]
        session.run()
        block = session.graph.blocks["picker"]
        expected = json.loads((ROOT / relative / "expected.json").read_bytes())
        assert block.state == ("pass" if relative == "suction_generated" else "fail"), block.error
        result = block.last_result
        assert result.outputs["report"] == expected
        assert block.preview_output == "graphics"
        cloud = result.outputs["graphics"]
        assert isinstance(cloud, PointCloud) and cloud.colors.shape == cloud.points.shape
        if not expected["eligible_picks"]:
            assert result.outputs["tcp"] is result.outputs["pregrasp"] is NO_VALUE
        else:
            assert result.outputs["tcp"]["target_frame"] == expected["frame"]
        for host_off in (False, True):
            block.parameters["render_graphics"] = host_off
            block.set_graphics_mode("off" if host_off else "inherit")
            with patch(
                "opencv_simple_bin_picking.dataflow.result_cloud", side_effect=AssertionError
            ):
                session.run()
            assert block.state in ("pass", "fail"), block.error
            assert block.last_result.outputs["graphics"] is NO_VALUE
            assert block.last_result.outputs["report"] == expected


@pytest.mark.local_examples
def test_example_hashes_and_raw_license_provenance():
    path = ROOT / "dev/sha256.json"
    manifest = json.loads(path.read_bytes())
    assert not any("__pycache__" in p or p.endswith((".pyc", ".pyo")) for p in manifest)
    for relative, digest in manifest.items():
        assert hashlib.sha256((path.parent / relative).read_bytes()).hexdigest() == digest, relative
    source = ROOT / "dev/real_tless/source"
    provenance = json.loads((source / "provenance.json").read_bytes())
    assert provenance["license"] == "CC-BY-4.0"
    for relative, digest in provenance["sha256"].items():
        assert hashlib.sha256((source / relative).read_bytes()).hexdigest() == digest
    for path in ROOT.rglob("*.json"):
        assert "OpenCVSimpleTools" not in path.read_text(encoding="utf-8")


@pytest.mark.local_examples
def test_real_canonical_camera_preserves_first_returns_and_fixed_training():
    source = ROOT / "dev/real_tless/source/test_primesense/000002"
    cameras = json.loads((source / "scene_camera.json").read_bytes())
    normalization = json.loads((ROOT / "dev/real_tless/normalization.json").read_bytes())
    recipes = []
    for frame, relative in TLESS_CASES.items():
        case = ROOT / relative
        raw = cv2.imread(str(source / f"depth/{frame:06}.png"), cv2.IMREAD_UNCHANGED)
        normalized = np.load(case / "assets/depth.npy", allow_pickle=False)
        dx, dy = normalization["pixel_shifts_xy"][str(frame)]
        y, x = np.indices(raw.shape)
        inside = (x + dx >= 0) & (x + dx < raw.shape[1]) & (y + dy >= 0) & (y + dy < raw.shape[0])
        expected = np.zeros_like(raw)
        expected[(y + dy)[inside], (x + dx)[inside]] = raw[inside]
        np.testing.assert_array_equal(normalized, expected)
        recipe = load_recipe(case / "assets/recipe.sbp")
        np.testing.assert_array_equal(
            recipe.camera.matrix, np.array(cameras["3"]["cam_K"]).reshape(3, 3)
        )
        assert recipe.depth_scale == cameras[str(frame)]["depth_scale"] == 0.1
        recipes.append((case / "assets/recipe.sbp").read_bytes())
    assert recipes[0] == recipes[1] == recipes[2]


@pytest.mark.local_examples
def test_save_as_keeps_sealed_recipe_bytes(tmp_path):
    original = ROOT / "suction_generated"
    with ProjectSession.open(original / "project.json") as session:
        session.save(tmp_path / "project.json")
        path = session.graph.blocks["picker"].parameters["recipe_path"]
        assert (tmp_path / path).read_bytes() == (original / "assets/recipe.sbp").read_bytes()
        assert session.inspect()["validation"]["valid"]
        session.run()
        assert session.graph.blocks["picker"].state == "pass"


@pytest.mark.local_examples
def test_novel_block_teaches_from_host_connected_publication(app, tmp_path):
    recipe = load_recipe(ROOT / "suction_generated/assets/recipe.sbp")

    class Source(Block):
        outputs = (Port("depth", "depth"), Port("camera", "data"))

        def process(self, inputs):
            return Result(
                {"depth": recipe.reference_depth.copy(), "camera": recipe.camera.record("mm")}
            )

    with ProjectSession(directory=tmp_path) as session:
        graph = session.graph
        source = graph.add(Source(block_id="source"))
        target = graph.add(session.registry.create("3d.simple_bin_picking", block_id="picker"))
        graph.connect(source.id, "depth", target.id, "depth")
        graph.connect(source.id, "camera", target.id, "camera")
        source.execute({})
        context = PluginDialogContext(graph, target)
        draft = target.parameters.copy()
        dialog = BinPickingDialog(None, draft, context)
        try:
            dialog.capture_reference()
            assert target.timing.count == 0
            assert dialog._reference_capture.publication_id
            dialog.fields["max_candidates"].setValue(64)
            dialog.preview_reference()
            deadline = time.monotonic() + 15
            while dialog._future is not None and time.monotonic() < deadline:
                app.processEvents()
                dialog.poll()
            assert dialog._future is None and dialog.session.trained
            dialog.stage()
            assert draft["recipe_path"] and target.parameters["recipe_path"] == ""
            restored = load_recipe(tmp_path / draft["recipe_path"], sha256=draft["sha256"])
            np.testing.assert_array_equal(restored.reference_depth, recipe.reference_depth)
        finally:
            dialog.done(0)
            context._close()
