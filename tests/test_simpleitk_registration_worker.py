"""Verify real child execution, process termination and registration handoff."""

import sys
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
import pytest

from opencv_dataflow import simpleitk_registration_worker as isolated
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"


@pytest.mark.parametrize(
    ("example", "block_id"),
    [("multiresolution_registration", "register"), ("affine_registration", "refine")],
)
def test_isolated_saved_registration_matches_the_inline_result(tmp_path, example, block_id):
    registry = builtin_registry()
    path = _EXAMPLES / example / "hippocampus_001.json"
    original = Graph.load(path, registry)
    saved = tmp_path / "isolated.json"
    try:
        original.run()
        inline = original.blocks[block_id].last_result.outputs
        dice = original.blocks["after"].last_result.outputs["metrics"]["dice"]
        original.blocks[block_id].parameters.update(execution_mode="isolated", worker_threads=2)
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        graph.set_run_profile("balanced")
        graph.run()
        assert all(n.state == "pass" for n in graph.processing_blocks()), [
            (n.name, n.error) for n in graph.processing_blocks() if n.state != "pass"
        ]
        fit = graph.blocks[block_id].last_result.outputs
        assert fit["info"]["execution_mode"] == "isolated"
        assert fit["info"]["worker_threads"] == 2
        assert inline["info"]["execution_mode"] == "in_process"
        np.testing.assert_allclose(fit["transform"], inline["transform"], atol=1e-6)
        assert same_geometry(fit["image"].image, inline["image"].image, tolerance=0)
        np.testing.assert_allclose(
            sitk.GetArrayFromImage(fit["image"].image),
            sitk.GetArrayFromImage(inline["image"].image),
            atol=0.001,
        )
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] == pytest.approx(dice)
        assert graph.blocks[block_id].last_result.payloads["transform"]["ticket"]["value"] == (
            "hippocampus_001"
        )
        progress = [
            e["data"]["phase"]
            for e in graph.activity.snapshot()["events"]
            if e["kind"] == "registration_progress" and e["source"]["id"] == block_id
        ]
        assert progress.count("level_started") == len(fit["info"]["levels"])
        assert progress[-1] == "resampling"
    finally:
        graph.close()


def _stalled_worker(monkeypatch):
    observed = []
    process_class = isolated.ManagedProcess

    def track(argv, cwd, environment, **kwargs):
        worker = process_class(argv, cwd, environment, **kwargs)
        observed.append((worker, cwd))
        return worker

    child = r"""from pathlib import Path
import time
Path('progress.jsonl').write_text(
    '{"phase":"level_started","message":"Stalled child entered preparation"}\n',
    encoding='utf-8',
)
time.sleep(60)
"""
    monkeypatch.setattr(isolated, "ManagedProcess", track)
    monkeypatch.setattr(isolated, "_worker_command", lambda: [sys.executable, "-I", "-c", child])
    return observed


@pytest.mark.parametrize("reason", ["cancel", "timeout"])
def test_isolated_registration_stops_an_unresponsive_child(monkeypatch, reason):
    observed = _stalled_worker(monkeypatch)
    stop = Event()
    registry = builtin_registry()
    timeout = 1.5 if reason == "timeout" else 15.0
    block = registry.create(
        "sitk.register_translation",
        parameters={"execution_mode": "isolated", "worker_timeout_seconds": timeout},
    )
    image = MedicalImage(sitk.GetImageFromArray(np.arange(96, dtype=np.float32).reshape(8, 12)))
    original_report = block.report_event

    def observe(kind, data=None, *args, **kwargs):
        original_report(kind, data, *args, **kwargs)
        if reason == "cancel" and kind == "registration_progress":
            stop.set()

    monkeypatch.setattr(block, "report_event", observe)
    started = monotonic()
    result = block.execute({"fixed": image, "moving": image}, cancelled=stop.is_set)
    assert monotonic() - started < 8.0
    assert len(observed) == 1
    worker, work = observed[0]
    assert worker.closed and worker.child_pid is not None
    assert worker.process.poll() is not None and not work.exists()
    if worker.job is not None:
        assert worker.job.handle is None
    assert not any(block.current_emissions.values())
    if reason == "timeout":
        assert result is None
        assert block.state == "error"
        assert "worker exceeded its 1.5 second time limit" in block.error
    else:
        assert stop.is_set() and block.state == "fail"
        assert result.event_data == {"status": "cancelled", "phase": "isolated worker"}
        assert all(value is NO_VALUE for value in result.outputs.values())


def test_isolated_affine_rejects_an_initial_transform_from_another_ticket():
    registry = builtin_registry()
    block = registry.create("sitk.register_affine", parameters={"execution_mode": "isolated"})
    image = MedicalImage(sitk.GetImageFromArray(np.arange(96, dtype=np.float32).reshape(8, 12)))
    clock = TicketClock()
    current = clock.issue("source", "fixed", "current")
    previous = clock.issue("source", "fixed", "previous")
    inputs = {
        "fixed": image,
        "moving": ValuePacket(image, {"ticket": current}),
        "initial_transform": ValuePacket(np.eye(3).tolist(), {"ticket": previous}),
    }
    assert block.execute(inputs) is None
    assert block.error_kind == "invalid"
    assert "Initial transform and moving have different tickets" in block.error
    assert not any(block.current_emissions.values())
