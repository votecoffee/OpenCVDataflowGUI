"""Check arrival-window behavior and evidence on recorded encoder replays."""

import json
from copy import deepcopy
from pathlib import Path
from shutil import copytree

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.assistant_cli import main
from opencv_dataflow.conveyor_arrival_window import ConveyorArrivalWindow
from opencv_dataflow.conveyor_witness_audit import audit_conveyor_witnesses
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)


def query(clock, count, source="encoder"):
    return ValuePacket(count, {"ticket": clock.issue(source)})


def arrivals(reading, *pairs):
    return {
        "model": "conveyor_arrivals_v1",
        "count": len(pairs),
        "items": [
            {
                "track_id": name,
                "crossing_encoder_count": target - 3,
                "arrival_encoder_count": target,
                "query_ticket_after": reading.payload["ticket"],
            }
            for name, target in pairs
        ],
        "qualification": {"offset_counts": 3},
    }


def encoder_report(reading=None, source="encoder"):
    return ValuePacket(
        {
            "model": "encoder_query_replay_report_v1",
            "encoder_source": source,
            "status": "missing_reading" if reading is None else "reading",
            "encoder_count": None if reading is None else reading.value,
        },
        {} if reading is None else reading.payload,
    )


def test_missing_encoder_hold_counts_consecutive_reports_and_requires_reset():
    clock = TicketClock()
    block = ConveyorArrivalWindow(parameters={"missing_query_hold_count": 2})
    before = query(clock, 20)
    block.execute(
        {
            "encoder": before,
            "encoder_report": encoder_report(before),
            "arrivals": arrivals(before, ("old", 25)),
        }
    )
    missing = {"encoder_report": encoder_report()}
    assert block.execute(missing).outputs["report"]["consecutive_missing_queries"] == 1
    recovered = query(clock, 21)
    fresh = block.execute({"encoder": recovered, "encoder_report": encoder_report(recovered)})
    assert fresh.passed and fresh.outputs["report"]["consecutive_missing_queries"] == 0
    assert block.execute(missing).passed
    held = block.execute(missing)
    assert not held.passed and held.outputs["report"]["reason"] == "missing_encoder_query_limit"
    assert held.outputs["report"]["consecutive_missing_queries"] == 2

    after = query(clock, 25)
    packet = {"encoder": after, "encoder_report": encoder_report(after)}
    frozen = block.execute(packet)
    assert frozen.outputs["due"] is NO_VALUE
    assert frozen.outputs["report"]["encoder_count"] == 21
    assert frozen.outputs["report"]["pending"][0]["track_id"] == "old"
    reset = block.execute({**packet, "reset": True})
    assert reset.passed and reset.outputs["report"]["pending"] == []
    assert reset.outputs["due"] is NO_VALUE
    replay_reset = {
        "previous_hold_reason": "missing_encoder_query_limit",
        "previous_encoder_count": 21,
        "discarded_pending_arrivals": 1,
    }
    assert reset.event_data["reset"] == replay_reset
    assert reset.outputs["report"]["reset"] == {
        **replay_reset,
        "discarded_arrivals": [{"track_id": "old", "arrival_encoder_count": 25}],
    }

    next_query = query(clock, 26)
    due = block.execute(
        {
            "encoder": next_query,
            "encoder_report": encoder_report(next_query),
            "arrivals": arrivals(next_query, ("new", 26)),
        }
    )
    assert due.passed and due.outputs["due"]["items"][0]["track_id"] == "new"


def test_enabled_encoder_hold_checks_matching_report_provenance():
    block = ConveyorArrivalWindow(parameters={"missing_query_hold_count": 1})
    clock = TicketClock()
    reading = query(clock, 25)
    mismatch = block.execute(
        {"encoder": reading, "encoder_report": encoder_report(reading, source="other")}
    )
    assert mismatch.outputs["report"]["reason"] == "encoder_report_mismatch"
    assert mismatch.outputs["due"] is NO_VALUE


@pytest.mark.parametrize(("direction", "sign"), [("increasing", 1), ("decreasing", -1)])
def test_arrival_waits_for_fresh_query_and_emits_once(direction, sign):
    clock = TicketClock()
    block = ConveyorArrivalWindow(parameters={"encoder_direction": direction})
    target = 2**60 + 5
    before = query(clock, target - 2 * sign)
    block.execute({"encoder": before})
    incoming = arrivals(before, ("part", target))
    camera_spatial = frame([140, 90], "frames:image")
    queued = block.execute({"arrivals": ValuePacket(incoming, {"spatial": camera_spatial})})
    assert queued.outputs["due"] is NO_VALUE
    assert queued.outputs["report"]["pending"] == [
        {"track_id": "part", "arrival_encoder_count": target}
    ]

    boundary = query(clock, target - sign)
    result = block.execute({"encoder": boundary})
    [due] = result.outputs["due"]["items"]
    assert due["arrival_encoder_count"] == target
    assert due["window_query_count"] == target - sign
    assert due["window_query_ticket"] == boundary.payload["ticket"]
    assert due["qualification"] == incoming["qualification"]
    assert due["camera_spatial"] == camera_spatial
    assert result.payloads["due"]["ticket"] == boundary.payload["ticket"]

    repeated = block.execute({"encoder": query(clock, target), "arrivals": incoming})
    assert repeated.outputs["due"] is NO_VALUE
    assert repeated.outputs["report"]["due_total"] == 1


def test_late_and_skipped_windows_keep_distinct_reasons():
    clock = TicketClock()
    block = ConveyorArrivalWindow()
    before = query(clock, 20)
    block.execute({"encoder": before, "arrivals": arrivals(before, ("queued", 25))})
    after = query(clock, 29)
    result = block.execute({"encoder": after, "arrivals": arrivals(after, ("late", 26))})
    assert result.outputs["due"] is NO_VALUE
    assert {row["track_id"]: row["reason"] for row in result.outputs["report"]["missed"]} == {
        "queued": "window_skipped",
        "late": "received_late",
    }
    assert result.outputs["report"]["missed_total"] == 2


def test_encoder_reverse_or_source_change_holds_until_reset():
    clock = TicketClock()
    block = ConveyorArrivalWindow()
    before = query(clock, 20)
    block.execute({"encoder": before, "arrivals": arrivals(before, ("queued", 25))})
    reverse = block.execute({"encoder": query(clock, 19)})
    assert reverse.outputs["report"]["reason"] == "encoder_reversed"
    assert block.execute({"encoder": query(clock, 25)}).outputs["due"] is NO_VALUE

    reset = block.execute({"encoder": query(clock, 10), "reset": True})
    assert reset.passed and reset.outputs["report"]["pending"] == []
    changed = block.execute({"encoder": query(clock, 11, source="other_encoder")})
    assert changed.outputs["report"]["reason"] == "encoder_stream_changed"


def test_capacity_and_conflict_leave_the_pending_arrival_intact():
    clock = TicketClock()
    block = ConveyorArrivalWindow(parameters={"maximum_arrivals": 1})
    before = query(clock, 20)
    block.execute({"encoder": before, "arrivals": arrivals(before, ("part", 25))})
    full = block.execute({"arrivals": arrivals(before, ("extra", 26))})
    assert full.outputs["report"]["reason"] == "arrival_history_full"
    conflict = block.execute({"arrivals": arrivals(before, ("part", 26))})
    assert conflict.outputs["report"]["reason"] == "arrival_count_conflict"
    [due] = block.execute({"encoder": query(clock, 26)}).outputs["due"]["items"]
    assert due["arrival_encoder_count"] == 25


def test_saved_window_replay_preserves_the_due_and_skipped_arrivals(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "window.json"
    with ProjectSession.open(case / "conveyor_arrival_window_replay.json") as session:
        session.save(saved)
    due, missed = [], []
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        window = graph.blocks["arrival_window"]
        for _ in range(15):
            graph.run()
            for packet in window.current_emissions.get("due", ()):
                due.extend(packet.value["items"])
            for packet in window.current_emissions.get("report", ()):
                assert packet.value["status"] != "held"
                missed.extend(packet.value["missed"])
        assert graph.sources_exhausted()

    [hit] = due
    [skip] = missed
    assert hit["arrival_encoder_count"] == hit["window_query_count"] == 327
    assert skip["arrival_encoder_count"] == 287 and skip["reason"] == "window_skipped"


@pytest.fixture(scope="module")
def audit_inputs():
    with ProjectSession.open(CASE / "conveyor_arrival_window_replay.json") as session:
        first = session.run(all_images=True)
    with ProjectSession.open(CASE / "conveyor_arrival_window_replay.json") as session:
        session.graph.blocks["arrival_window"].parameters["lag_counts"] = 4
        wider = session.run(all_images=True)
    witness = json.loads((CASE / "assets/offset_independent_witnesses.json").read_bytes())
    return first, wider, witness


def audit(receipt, witness, tolerance):
    return audit_conveyor_witnesses(
        receipt,
        witness,
        "arrival_witness",
        offset_id="arrival_offset",
        window_id="arrival_window",
        maximum_trigger_error_counts=tolerance,
    )


def test_saved_receipt_distinguishes_prediction_and_trigger(audit_inputs, tmp_path, capsys):
    first, _, _ = audit_inputs
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(first), encoding="utf-8")
    status = main(
        [
            "audit-conveyor-witnesses",
            str(path),
            "--witnesses",
            str(CASE / "assets/offset_independent_witnesses.json"),
            "--block",
            "arrival_witness",
            "--offset",
            "arrival_offset",
            "--qualification",
            str(CASE / "assets/conveyor_arrival_qualification.json"),
            "--window",
            "arrival_window",
            "--maximum-trigger-error-counts",
            "1",
        ]
    )
    assert status == 1
    result = json.loads(capsys.readouterr().out)["data"]
    assert result["prediction_passed"] and not result["passed"]
    assert result["independence"]["independent_recording"]
    window = result["window"]
    assert window["counts"] == {"window_skipped": 1, "verified": 1}
    assert window["unpaired_events"] == window["issues"] == []
    assert {row["arrival_count"]: row["status"] for row in window["witnesses"]} == {
        287: "window_skipped",
        327: "verified",
    }


def test_trigger_tolerance_uses_emitted_query_count(audit_inputs):
    _, wider, witness = audit_inputs
    audit_pass = audit(wider, witness, 5)
    assert audit_pass["passed"]
    evidence = audit_pass["window"]["witnesses"]
    assert [(row["query_count"], row["trigger_error_counts"]) for row in evidence] == [
        (291, 5),
        (327, -1),
    ]
    audit_fail = audit(wider, witness, 4)
    assert not audit_fail["passed"]
    assert audit_fail["window"]["counts"] == {"trigger_error_exceeded": 1, "verified": 1}


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("remove_due_emission", "due_emission_mismatch"),
        ("remove_query_emission", "due_query_mismatch"),
    ],
)
def test_retained_results_cannot_prove_a_trigger(audit_inputs, change, code):
    first, _, witness = audit_inputs
    receipt = deepcopy(first)
    records = next(
        {row["id"]: row for row in run["blocks"]}
        for run in receipt["runs"]
        if any(row["id"] == "arrival_window" and row["emitted"].get("due") for row in run["blocks"])
    )
    if change == "remove_due_emission":
        records["arrival_window"]["emitted"].pop("due")
    else:
        records["query"]["emitted"].pop("value")
    result = audit(receipt, witness, 1)
    assert result["prediction_passed"] and not result["passed"]
    assert result["window"]["counts"] == {"window_skipped": 1, "missing_window_event": 1}
    assert [item["code"] for item in result["window"]["issues"]] == [code]


@pytest.mark.parametrize(
    ("project", "witness_file", "miss", "miss_count", "first_trigger", "second_trigger"),
    [
        (
            "comparison",
            "offset_independent_witnesses.json",
            "window_skipped",
            291,
            285,
            327,
        ),
        (
            "holdout",
            "arrival_lead_holdout_witnesses.json",
            "received_late",
            299,
            None,
            329,
        ),
    ],
)
def test_lead_count_replays_distinguish_skipped_windows_from_late_estimates(
    project, witness_file, miss, miss_count, first_trigger, second_trigger
):
    with ProjectSession.open(CASE / f"conveyor_arrival_lead_{project}.json") as session:
        receipt = session.run(all_images=True)
    witness = json.loads((CASE / "assets" / witness_file).read_bytes())
    qualification = json.loads((CASE / "assets/conveyor_arrival_qualification.json").read_bytes())
    for block, trigger in (("arrival_window", None), ("earlier_window", first_trigger)):
        report = audit_conveyor_witnesses(
            receipt,
            witness,
            "arrival_witness",
            offset_id="arrival_offset",
            qualification=qualification,
            window_id=block,
            maximum_trigger_error_counts=1,
        )
        assert report["prediction_passed"] and report["independence"]["independent_recording"]
        assert report["passed"] is (trigger is not None)
        first, second = report["window"]["witnesses"]
        if trigger is None:
            assert (first["status"], first["observed_encoder_count"]) == (miss, miss_count)
            assert "trigger_error_counts" not in first
        else:
            assert (first["status"], first["query_count"], first["trigger_error_counts"]) == (
                "verified",
                trigger,
                -1,
            )
        assert (second["status"], second["query_count"], second["trigger_error_counts"]) == (
            "verified",
            second_trigger,
            -1,
        )


def test_tighter_crossing_deadband_recovers_a_late_estimate():
    with ProjectSession.open(CASE / "conveyor_crossing_deadband_replay.json") as session:
        receipt = session.run(all_images=True)
    witness = json.loads((CASE / "assets/arrival_lead_holdout_witnesses.json").read_bytes())
    baseline, tighter = [
        audit_conveyor_witnesses(
            receipt,
            witness,
            verifier,
            line_id=line,
            offset_id=offset,
            window_id=window,
            maximum_trigger_error_counts=1,
        )
        for line, offset, verifier, window in (
            ("crossing", "arrival_offset", "arrival_witness", "earlier_window"),
            ("tighter_crossing", "tighter_offset", "tighter_witness", "tighter_window"),
        )
    ]
    assert baseline["prediction_passed"] and tighter["passed"]
    assert not baseline["passed"]
    lower = baseline["window"]["witnesses"][0]
    assert (lower["status"], lower["observed_encoder_count"]) == ("received_late", 299)
    [deferred] = baseline["witnesses"][0]["line_diagnostics"]
    assert deferred["reason"] == "crossing_waiting_in_deadband"
    assert (deferred["encoder_after"], deferred["signed_distance_after_pixels"]) == (293, -0.5)
    assert [
        (row["query_count"], row["trigger_error_counts"]) for row in tighter["window"]["witnesses"]
    ] == [(293, -1), (329, -1)]


def test_finer_encoder_queries_use_a_retained_camera_ticket():
    with ProjectSession.open(CASE / "conveyor_interleaved_encoder_replay.json") as session:
        receipt = session.run(all_images=True)
    assert receipt["stop_reason"] == "sources_exhausted"
    assert len(receipt["runs"]) == 43
    for cycle in receipt["runs"]:
        records = {row["id"]: row for row in cycle["blocks"]}
        new_camera_frame = (cycle["run"] - 1) % 3 == 0
        assert bool(records["frames"]["emitted"].get("image")) is new_camera_frame
        assert bool(records["frames"]["emitted"].get("ticket")) is new_camera_frame
        assert records["query"]["emitted"]["value"] == 1
        assert records["project"]["emitted"]["projection"] == 1

    witness = json.loads((CASE / "assets/arrival_lead_holdout_witnesses.json").read_bytes())
    result = audit_conveyor_witnesses(
        receipt,
        witness,
        "arrival_witness",
        offset_id="arrival_offset",
        window_id="earlier_window",
        maximum_trigger_error_counts=1,
    )
    assert result["passed"]
    first, second = result["window"]["witnesses"]
    assert (first["cycle"], first["query_count"], first["trigger_error_counts"]) == (20, 295, 1)
    assert (second["query_count"], second["trigger_error_counts"]) == (329, -1)
    assert (
        result["witnesses"][0]["predictions"][0]["capture"]["value"] == "lead_holdout_frame_06.png"
    )


@pytest.mark.parametrize("recording", ["missing_sample", "irregular"])
def test_saved_encoder_hold_replay_latches_only_on_missing_queries(recording):
    with ProjectSession.open(CASE / "conveyor_encoder_query_hold_replay.json") as session:
        session.graph.blocks["query"].parameters["path"] = (
            f"assets/encoder_queries_{recording}.json"
        )
        receipt = session.run(all_images=True)
    assert receipt["complete"] and receipt["stop_reason"] == "sources_exhausted"
    assert len(receipt["runs"]) == 43
    holds, guarded_due, baseline_due = [], [], []
    for run in receipt["runs"]:
        blocks = {block["id"]: block for block in run["blocks"]}
        guarded, baseline = blocks["guarded_window"], blocks["earlier_window"]
        report = guarded["outputs"]["report"]
        if report["status"] == "held":
            assert report["reason"] == "missing_encoder_query_limit"
            assert report["consecutive_missing_queries"] == 1
            holds.append(run["run"])
        for block, counts in [(guarded, guarded_due), (baseline, baseline_due)]:
            if block["emitted"].get("due"):
                counts.extend(row["window_query_count"] for row in block["outputs"]["due"]["items"])
    if recording == "missing_sample":
        assert holds == list(range(20, 44))
        assert guarded_due == [] and baseline_due == [329]
    else:
        assert holds == []
        assert guarded_due == baseline_due == [294, 329]


def test_saved_encoder_recovery_records_acknowledgment_and_resumes_arrival():
    with ProjectSession.open(CASE / "conveyor_encoder_query_recovery_replay.json") as session:
        receipt = session.run(all_images=True)
    assert receipt["complete"] and receipt["stop_reason"] == "sources_exhausted"
    acknowledgments = [
        (run["run"], row["outputs"]["value"])
        for run in receipt["runs"]
        for row in run["blocks"]
        if row["id"] == "reset_ack" and row["emitted"].get("value")
    ]
    assert acknowledgments == [(24, True)]
    witness = json.loads((CASE / "assets/arrival_lead_holdout_witnesses.json").read_bytes())
    audit = audit_conveyor_witnesses(
        receipt,
        witness,
        "arrival_witness",
        offset_id="arrival_offset",
        window_id="guarded_window",
        maximum_trigger_error_counts=1,
    )
    assert audit["prediction_passed"] and not audit["passed"]
    result = audit["window"]
    assert result["counts"] == {"window_held": 1, "verified": 1}
    assert [issue["cycle"] for issue in result["issues"] if issue["code"] == "window_held"] == [
        20,
        21,
        22,
        23,
    ]
    assert result["resets"] == [
        {
            "cycle": 24,
            "previous_hold_reason": "missing_encoder_query_limit",
            "previous_encoder_count": 293,
            "discarded_pending_arrivals": 0,
        }
    ]
    assert result["witnesses"][0]["hold_reason"] == "missing_encoder_query_limit"
    assert result["witnesses"][1]["query_count"] == 329


@pytest.mark.parametrize("change", [None, "previous_pending", "legacy_count"])
def test_saved_reset_accounts_for_discarded_pending_arrival(change):
    with ProjectSession.open(CASE / "conveyor_encoder_reset_discard_replay.json") as session:
        receipt = session.run(all_images=True)
    assert receipt["complete"] and receipt["stop_reason"] == "sources_exhausted"
    reset_report = next(
        block["outputs"]["report"]
        for block in receipt["runs"][23]["blocks"]
        if block["id"] == "guarded_window"
    )
    [discarded] = reset_report["reset"]["discarded_arrivals"]
    assert discarded["arrival_encoder_count"] == 295
    if change == "previous_pending":
        previous = next(
            block["outputs"]["report"]
            for block in receipt["runs"][22]["blocks"]
            if block["id"] == "guarded_window"
        )
        previous["pending"] = []
    elif change == "legacy_count":
        reset_report["reset"].pop("discarded_arrivals")

    witness = json.loads((CASE / "assets/arrival_lead_holdout_witnesses.json").read_bytes())
    audit = audit_conveyor_witnesses(
        receipt,
        witness,
        "arrival_witness",
        offset_id="arrival_offset",
        window_id="guarded_window",
        maximum_trigger_error_counts=1,
    )
    assert audit["prediction_passed"] and not audit["passed"]
    window = audit["window"]
    first, second = window["witnesses"]
    assert first["track_id"] == discarded["track_id"]
    assert second["status"] == "verified" and second["query_count"] == 329
    if change is None:
        assert first["status"] == "discarded_on_reset" and first["cycle"] == 24
    else:
        assert first["status"] == "missing_window_event"
    mismatch = {"cycle": 24, "code": "reset_pending_mismatch"}
    assert (mismatch in window["issues"]) == (change == "previous_pending")
