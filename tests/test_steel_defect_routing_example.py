"""Replay agreement routing on the attributed CR7-DET test images."""

import json
from pathlib import Path

import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import NO_VALUE

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CASE = EXAMPLES / "Simple Plugins/image_classification/steel_defect_routing"


@pytest.mark.local_examples
def test_frozen_steel_models_route_agreement_after_save_as(tmp_path):
    target = tmp_path / "steel routing.json"
    with ProjectSession.open(CASE / "agreement_routing.json") as session:
        session.save(target)

    annotations = json.loads((CASE / "ground_truth.json").read_bytes())
    truth = {row["path"]: row["label"] for row in annotations}
    evaluation = json.loads((CASE / "evaluation.json").read_bytes())
    results = {}
    with ProjectSession.open(target) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        def outputs(key):
            block = graph.blocks[key]
            assert not block.error and block.last_result is not None
            return block.last_result.outputs

        for texture, color in zip(
            evaluation["surface_texture"]["test"], evaluation["color_and_layout"]["test"],
            strict=True,
        ):
            assert texture["path"] == color["path"]
            session.run()
            assert (outputs("classifier")["label"], outputs("color")["label"]) == (
                texture["label"], color["label"],
            )
            agreed = texture["label"] == color["label"]
            route = outputs("route")
            assert (route["case_1"] is not NO_VALUE) == agreed
            assert (route["default"] is not NO_VALUE) == (not agreed)
            assert outputs("agreement")["matches"] == ([texture["label"]] if agreed else [])
            judgment = outputs("judgment")["judgment"]
            assert judgment["passed"] == agreed
            if not agreed:
                assert any(reason["code"] == "classifier_disagreement"
                           for reason in judgment["fail_reasons"])
            results[texture["path"]] = texture["label"] if agreed else None

        routed = {path: label for path, label in results.items() if label is not None}
        assert len(routed) == 27 and len(results) - len(routed) == 15
        assert {path: label for path, label in routed.items() if label != truth[path]} == {
            "images/test/pit/06.jpg": "Macular discoloration",
            "images/test/linear_scratch/06.jpg": "Inclusion",
        }
        filmstrip = graph.filmstrip.snapshot()
        assert len(filmstrip) == 42
        assert [row["state"] for row in filmstrip] == [
            "pass" if label is not None else "fail" for label in results.values()
        ]
