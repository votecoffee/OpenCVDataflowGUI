import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.matrox_gtx import CaptureError, MatroxGtxCapture, acquire_matrox_capture
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.validation import prepare_graph

EXAMPLE = Path(__file__).parents[1] / "examples" / "industrial integration" / "matrox_gtx"


def test_relocated_example_separates_camera_decision_from_raw_calibration(tmp_path):
    case = tmp_path / "case"
    shutil.copytree(EXAMPLE, case)
    registry = builtin_registry()
    graph = Graph.load(case / "project.json", registry)
    saved = tmp_path / "saved.json"
    graph.save(saved)
    graph = Graph.load(saved, registry)
    graph.run()
    capture, grid = (graph.blocks[name] for name in ("capture", "grid"))
    out = capture.last_result.outputs
    assert capture.state == "pass"
    assert out["capture_ok"] is True and out["inspection_passed"] is False
    assert out["image"].shape == (300, 420)
    assert out["image"].dtype == np.uint8
    assert out["annotated"].shape == (300, 420, 3)
    assert out["measurements"]["axis_words"]["x"] == 120
    assert out["measurements"]["report_values"]["Focus"] == 11.25
    payload = capture.current_emissions["image"][0].payload
    assert payload["ticket"] == out["ticket"]
    assert payload["matrox_capture"]["capture_id"] == out["info"]["capture_id"]
    assert grid.state == "pass"
    assert len(grid.last_result.outputs["corners"]) == 24


@pytest.mark.parametrize("fault", ["hash", "report", "group", "release", "assembly"])
def test_invalid_receipt_suppresses_stale_image_and_station_result(tmp_path, fault):
    case = tmp_path / "capture"
    shutil.copytree(EXAMPLE / "capture", case)
    receipt_path = case / "shot.json"
    block = MatroxGtxCapture(parameters={"receipt_path": str(receipt_path)})
    assert block.execute({}).passed
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if fault == "hash":
        with (case / "frame.png").open("ab") as file:
            file.write(b"changed")
    elif fault == "report":
        path = case / "frame.txt"
        raw = path.read_bytes().replace(
            b"Overall Pass or Fail: Fail", b"Overall Pass or Fail: Pass",
        )
        path.write_bytes(raw)
        entry = next(item for item in receipt["files"] if item["name"] == "frame.txt")
        entry["sha256"] = hashlib.sha256(raw).hexdigest()
    elif fault == "group":
        receipt["files"][0]["remote"] = "demo/another-capture.png"
    elif fault == "release":
        receipt["outputs_released"] = False
    else:
        receipt["words_34_48"][2] += 3
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    result = block.execute({})
    assert block.state == "fail"
    assert result.outputs["capture_ok"] is False
    assert result.outputs["inspection_passed"] is NO_VALUE
    assert result.outputs["image"] is NO_VALUE
    assert not block.current_emissions["image"]
    assert not block.last_output_images
    assert result.outputs["ticket"] is not NO_VALUE


def test_replay_preserves_external_ticket_identity():
    block = MatroxGtxCapture(
        parameters={"receipt_path": str(EXAMPLE / "capture" / "shot.json")}
    )
    block.ticket_settings["mode"] = "external"
    result = block.execute({"ticket": "grid-capture-1"})
    assert result.outputs["ticket"]["value"] == "grid-capture-1"
    assert block.current_emissions["image"][0].payload["ticket"] == result.outputs["ticket"]


def test_live_waits_for_opt_in_enable_and_rising_trigger_across_copies(monkeypatch):
    calls = []

    def fake_acquire(timeout, cancelled, include_annotated):
        calls.append(timeout)
        from opencv_dataflow.matrox_gtx import read_matrox_capture

        return read_matrox_capture(EXAMPLE / "capture" / "shot.json", include_annotated)

    monkeypatch.setattr("opencv_dataflow.matrox_gtx.acquire_matrox_capture", fake_acquire)
    block = MatroxGtxCapture(parameters={"mode": "live"})
    assert block.execute({"trigger": True, "enable": True}).outputs["ticket"] is NO_VALUE
    block.parameters["live_enabled"] = True
    assert block.execute({"trigger": True}).outputs["capture_ok"] is NO_VALUE
    assert block.execute({"trigger": False, "enable": True}).outputs["capture_ok"] is NO_VALUE
    out = block.execute({"trigger": True, "enable": True}).outputs
    assert out["capture_ok"] is True and out["annotated"] is NO_VALUE
    continued = MatroxGtxCapture(parameters=block.parameters)
    continued.copy_runtime_from(block)
    assert continued.execute({"trigger": True, "enable": True}).outputs["ticket"] is NO_VALUE
    assert calls == [85.0]


def test_image_validation_refuses_live_matରox_as_secondary_source():
    registry = builtin_registry()
    graph = Graph()
    graph.add(registry.create("input.demo", block_id="demo"))
    graph.add(registry.create("input.matrox_gtx", block_id="camera", parameters={"mode": "live"}))
    with pytest.raises(ValueError, match="Validation cannot trigger Matrox cameras"):
        prepare_graph(graph.to_dict(), {"source": "demo", "cases": []}, registry, EXAMPLE)


def test_local_bridge_is_owned_and_uncertain_receipt_latches(monkeypatch, tmp_path):
    root = tmp_path / "captures"
    root.mkdir()
    bridge = tmp_path / "gtx.py"
    # This fake bridge has no device code. It exercises the actual isolated child and guard.
    bridge.write_text(
        "import os\nfrom shutil import copytree\n"
        "def shot(dest, password):\n"
        "    assert 'OPENCV_DATAFLOW_MATROX_GTX_PASSWORD' not in os.environ\n"
        "    assert password == 'synthetic'\n"
        f"    copytree({str(EXAMPLE / 'capture')!r}, dest)\n",
        encoding="utf-8",
    )
    for key, value in {
        "PYTHON": sys.executable, "BRIDGE": str(bridge), "CAPTURE_ROOT": str(root),
        "PASSWORD": "synthetic",
    }.items():
        monkeypatch.setenv("OPENCV_DATAFLOW_MATROX_GTX_" + key, value)
    image, _, passed, _, _ = acquire_matrox_capture(20, lambda: False, False)
    assert image.shape == (300, 420)
    assert not passed and not (root / "acquisition.hold").exists()

    bridge.write_text(
        "def shot(dest, password):\n    dest.mkdir()\n    raise ValueError(password)\n",
        encoding="utf-8",
    )
    with pytest.raises(CaptureError, match="acquisition held") as failure:
        acquire_matrox_capture(20, lambda: False, False)
    assert "synthetic" not in str(failure.value)
    attempts = {path for path in root.iterdir() if path.is_dir()}
    assert len(attempts) == 2
    assert (root / "acquisition.hold").is_file()
    with pytest.raises(CaptureError, match="active or held"):
        acquire_matrox_capture(20, lambda: False, False)
    assert {path for path in root.iterdir() if path.is_dir()} == attempts
