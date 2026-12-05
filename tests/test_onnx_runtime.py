"""Exercise the standalone CPU backend through registered blocks and saved graphs."""

import json
import os
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.dnn_blocks import DNNInference
from opencv_dataflow.dnn_profiling import ProfileDNN
from opencv_dataflow.ml_common import selected_tensor
from opencv_dataflow.model_contracts import export_contract
from opencv_dataflow.payloads import NO_VALUE

BASE = Path(__file__).resolve().parents[1] / "examples/Optional packages/ONNX Runtime"
IMAGE = np.full((8, 8, 3), [20, 40, 200], np.uint8)


@pytest.fixture
def runtime():
    return pytest.importorskip("onnxruntime")


def block(block_type=DNNInference, **updates):
    return block_type(
        parameters={
            "runtime": "onnxruntime_cpu",
            "model_path": str(BASE / "assets/single.onnx"),
            "width": 8,
            "height": 8,
            "output_names": ["scores"],
            **updates,
        }
    )


@pytest.mark.parametrize("case,label", [("single", "red"), ("multi", "red"), ("batch", "green")])
def test_saved_projects_cpu_provider_and_arithmetic(case, label, runtime):
    with closing(Graph.load(BASE / (case + ".json"), builtin_registry())) as graph:
        graph.run()
        model = graph.blocks["multi" if case == "multi" else "infer"]
        assert model.last_result is not None, model.error
        classify = graph.blocks["classify"]
        assert classify.last_result is not None, classify.error
        assert classify.last_result.outputs["label"] == label
        result = model.last_result.outputs
        calls = result["receipt"]["calls"]
        assert len(calls) == (2 if case == "batch" else 1)
        json.dumps(result["receipt"], allow_nan=False)
        for call in calls:
            assert call["selected_execution"] == {
                "runtime": "onnxruntime_cpu",
                "target": "cpu",
                "provider": "CPUExecutionProvider",
                "intra_op_threads": 1,
                "inter_op_threads": 1,
            }
            assert call["model_import"]["providers"] == ["CPUExecutionProvider"]
            assert call["model_import"]["runtime_version"] == runtime.__version__
            assert call["model_import"]["transport"] == "memory_buffer"
            assert not call["native_placement_verified"] and call["fallback"] is None
            assert call["runtime_timing"]["forward_wall_ms"] >= 0
        assert calls[0]["runtime_timing"]["session_creation_ms"] > 0
        assert not calls[0]["cache_reused"]
        rgb = np.array([200, 40, 20]) / 255
        if case == "single":
            assert list(result["tensors"]) == ["squares", "scores"]
            assert [record["name"] for record in calls[0]["inputs"]] == ["image"]
            assert "image" in calls[0]["preprocessing"]
            native = graph.blocks["opencv"]
            assert native.last_result is not None, native.error
            for name, expected in (("scores", rgb), ("squares", rgb**2)):
                actual = selected_tensor(result["tensors"], name)
                np.testing.assert_allclose(actual, [expected], atol=2e-6)
                baseline = selected_tensor(native.last_result.outputs["tensors"], name)
                np.testing.assert_allclose(actual, baseline, atol=2e-6)
        elif case == "multi":
            assert list(result["tensors"]) == ["left_mean", "scores"]
            gray = np.dot(rgb, [0.299, 0.587, 0.114])
            np.testing.assert_allclose(
                selected_tensor(result["tensors"], "scores"), [rgb - gray], atol=2e-6
            )
            assert {record["name"] for record in calls[0]["inputs"]} == {"left", "right"}
        else:
            assert [call["inputs"][0]["shape"][0] for call in calls] == [2, 1]
            assert (
                calls[1]["cache_reused"]
                and calls[1]["runtime_timing"]["session_creation_ms"] is None
            )
            assert len(result["results"].items) == 3
            for index, item in enumerate(result["results"].items):
                assert item.value["receipt"]["group_index"] == index
                assert item.payload["ticket"]
                # Each independently sourced image has a different dominant channel.
                assert selected_tensor(item.value["tensors"], "scores").argmax() == index


@pytest.mark.usefixtures("runtime")
def test_cache_recovery_and_live_backend_switch():
    with closing(block(engine="new", target="cuda", fusion=False)) as model:
        first = model.execute({"image": IMAGE})
        assert first is not None, model.error
        session = model._net
        model.parameters.update(width=12, height=10)
        warm = model.execute({"image": IMAGE})
        assert warm.outputs["receipt"]["calls"][0]["cache_reused"] and model._net is session
        model.parameters["ort_threads"] = 2
        later = model.execute({"image": IMAGE})
        assert not later.outputs["receipt"]["calls"][0]["cache_reused"]
        assert model._net is not session
        model.parameters["input_name"] = "wrong"
        assert model.execute({"image": IMAGE}) is None and "input names" in model.error
        assert model._net is None and not any(model.current_emissions.values())
        model.parameters.update(input_name="", runtime="opencv", target="cpu", fusion=True)
        assert model.execute({"image": IMAGE}) is not None, model.error
        model.parameters.update(runtime="onnxruntime_cpu", receipt_mode="off")
        output = model.execute({"image": IMAGE})
        assert output.outputs["receipt"] is NO_VALUE


@pytest.mark.usefixtures("runtime")
def test_runtime_contract_and_fresh_byte_validation(tmp_path):
    with closing(block()) as model:
        document = export_contract(model, tmp_path / "cpu")
        settings = document["configuration"]
        assert settings["runtime"] == "onnxruntime_cpu" and settings["ort_threads"] == 1
        assert "engine" not in settings
        model.project_dir = tmp_path
        model.parameters.update(contract_path="cpu/contract.json", model_path="")
        runtime_output = model.execute({"image": IMAGE})
        assert runtime_output.outputs["receipt"]["calls"][0]["configuration_verified"]
        model.parameters["runtime"] = "opencv"
        assert model.execute({"image": IMAGE}) is None and "settings differ" in model.error
        model.parameters.update(runtime="onnxruntime_cpu", receipt_mode="off")
        assert model.execute({"image": IMAGE}).passed
        path = tmp_path / "cpu/model.onnx"
        raw, stamp = path.read_bytes(), path.stat()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert model.execute({"image": IMAGE}) is None and "checksum" in model.error
        assert model._net is None and not any(model.current_emissions.values())


@pytest.mark.usefixtures("runtime")
def test_profiling_optional_keeps_output_and_required_fails_without_layer_evidence():
    with closing(block(ProfileDNN)) as model:
        result = model.execute({"image": IMAGE})
        assert result is not None, model.error
        profile = result.outputs["profile"]
        assert profile["status"] == "unavailable"
        assert profile["native_call_count"] == 1 and profile["layer_records"] == 0
        assert (
            profile["forward_wall_ms"]
            == (result.outputs["receipt"]["calls"][0]["runtime_timing"]["forward_wall_ms"])
        )
        model.parameters["profile_mode"] = "required"
        assert model.execute({"image": IMAGE}) is None
        assert "Required DNN layer profiling unavailable" in model.error
        assert not any(model.current_emissions.values())


def test_missing_extra_is_contained_and_opencv_remains_available(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with closing(block()) as model:
        assert model.execute({"image": IMAGE}) is None and ".[onnxruntime]" in model.error
        assert model._net is None and not any(model.current_emissions.values())
        model.parameters.update(runtime="opencv", engine="new")
        assert model.execute({"image": IMAGE}) is not None, model.error
