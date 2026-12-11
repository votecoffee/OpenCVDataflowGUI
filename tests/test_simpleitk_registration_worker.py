"""Verify real child execution, process termination and registration handoff."""

import sys
from threading import Event
from time import monotonic

import numpy as np
import pytest

from opencv_dataflow import simpleitk_registration_worker as isolated
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import ValuePacket
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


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
