"""Exercise registration progress and native cancellation through normal graph runs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE
from opencv_dataflow.simpleitk_image import MedicalImage

sitk = pytest.importorskip("SimpleITK")


def _graph():
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    return Graph.load(
        root / "multiresolution_registration/hippocampus_001.json", builtin_registry()
    )


def _registration_events(graph, kind):
    return [
        event
        for event in graph.activity.snapshot()["events"]
        if event["kind"] == kind and event["source"]["id"] == "register"
    ]


def _assert_cancelled(block, phase):
    assert block.state == "fail"
    assert not block.error
    assert block.last_result.event_data == {"status": "cancelled", "phase": phase}
    assert block.last_result.fail_reasons[0]["code"] == "registration_cancelled"
    assert all(value is NO_VALUE for value in block.last_result.outputs.values())
    assert not any(block.current_emissions.values())
    assert not block.last_output_images


def test_cancelling_live_registration_suppresses_downstream_work_and_allows_retry(monkeypatch):
    graph = _graph()
    graph.set_run_profile("balanced")
    register = graph.blocks["register"]
    observed, release, stop = Event(), Event(), Event()
    original_report = register.report_event

    def pause_after_first_iteration(kind, data=None, *args, **kwargs):
        original_report(kind, data, *args, **kwargs)
        if (
            kind == "registration_progress"
            and data["phase"] == "iteration"
            and not observed.is_set()
        ):
            observed.set()
            assert release.wait(10)

    monkeypatch.setattr(register, "report_event", pause_after_first_iteration)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(graph.run, stop.is_set)
            try:
                assert observed.wait(10)
                progress = _registration_events(graph, "registration_progress")
                assert [event["data"]["phase"] for event in progress] == [
                    "level_started",
                    "iteration",
                ]
                assert progress[-1]["severity"] == "INFO"
                assert progress[-1]["data"]["level"] == 1
                assert progress[-1]["data"]["level_count"] == 3
                assert progress[-1]["data"]["iteration"] == 1
                assert (
                    progress[-1]["invocation"]
                    == _registration_events(graph, "start")[0]["invocation"]
                )
                assert [ticket["value"] for ticket in progress[-1]["tickets"]] == [
                    "hippocampus_001"
                ]
                assert not _registration_events(graph, "finish")
            finally:
                stop.set()
                release.set()
            future.result(timeout=10)
        _assert_cancelled(register, "optimization")
        assert len(_registration_events(graph, "registration_progress")) == 2
        cancel = _registration_events(graph, "registration_cancelled")
        assert len(cancel) == 1 and cancel[0]["severity"] == "WARNING"
        assert cancel[0]["invocation"] == progress[-1]["invocation"]
        assert not _registration_events(graph, "exception")
        labels = graph.blocks["recover_labels"]
        assert labels.state == "skipped" and labels.last_result is None

        graph.run()
        assert register.state == "pass", register.error
        np.testing.assert_allclose(
            register.last_result.outputs["offset_xyz"], [-9, 7, -5], atol=0.005
        )
        assert labels.state == "pass"
        finished = [
            event["data"]["level"]
            for event in _registration_events(graph, "registration_progress")
            if event["data"]["phase"] == "level_finished"
        ]
        assert finished == [1, 2, 3]
    finally:
        graph.close()


def test_stop_during_native_resampling_publishes_no_partial_outputs(monkeypatch):
    graph = _graph()
    register = graph.blocks["register"]
    stop, final_resampling = Event(), Event()
    original_report = register.report_event
    original = sitk.ResampleImageFilter

    def observe_progress(kind, data=None, *args, **kwargs):
        original_report(kind, data, *args, **kwargs)
        if kind == "registration_progress" and data["phase"] == "resampling":
            final_resampling.set()

    def stop_final_resampling():
        if final_resampling.is_set():
            stop.set()

    def observed_resampler():
        resampler = original()
        resampler.AddCommand(sitk.sitkProgressEvent, stop_final_resampling)
        return resampler

    monkeypatch.setattr(register, "report_event", observe_progress)
    monkeypatch.setattr(sitk, "ResampleImageFilter", observed_resampler)
    try:
        graph.run(stop.is_set)
        assert final_resampling.is_set()
        assert stop.is_set()
        _assert_cancelled(register, "resampling")
        assert graph.blocks["recover_labels"].last_result is None
        assert not _registration_events(graph, "exception")
    finally:
        graph.close()


def test_lean_omits_progress_and_keeps_cancellation_warning():
    graph = _graph()
    graph.set_run_profile("lean")
    try:
        graph.run()
        register = graph.blocks["register"]
        assert register.state == "pass"
        assert not _registration_events(graph, "registration_progress")

        native = sitk.GetImageFromArray(np.arange(64, dtype=np.float32).reshape(8, 8))
        image = MedicalImage(native)
        register.execute({"fixed": image, "moving": image}, cancelled=lambda: True)
        _assert_cancelled(register, "preparation")
        cancel = _registration_events(graph, "registration_cancelled")
        assert len(cancel) == 1 and cancel[0]["severity"] == "WARNING"
        assert not _registration_events(graph, "registration_progress")
    finally:
        graph.close()
