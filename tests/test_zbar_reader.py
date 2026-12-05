"""Check ZBar's native barcode data, location, and graph outputs."""

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.code_readers import code_graphics
from opencv_dataflow.core import Graph
from opencv_dataflow.zbar_reader import ReadZBarBarcode, _backend, _record

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/opencv tools/zbar_reading"


@pytest.fixture
def zbar():
    try:
        return _backend()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def test_saved_example_keeps_native_codes_and_source_graphics(zbar):
    graph = Graph.load(EXAMPLE / "zbar_reading.json", builtin_registry())
    try:
        graph.set_run_profile("debug")
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        result = graph.blocks["all_codes"].last_result
        assert result.outputs["count"] == 4
        by_text = {code["text"]: code for code in result.outputs["codes"]}
        assert set(by_text) >= {"ZBAR-QR-42", "LOT-042", "5901234123457"}
        assert set(by_text) & {"0036000291452", "036000291452"}
        rotated = by_text["LOT-042"]
        assert rotated["symbology"] == "CODE128"
        assert rotated["bytes_hex"] == b"LOT-042".hex()
        assert isinstance(rotated["quality"], int)
        assert rotated["pose_available"]
        report = result.outputs["report"]
        assert report["orientation_available"] is zbar.ORIENTATION_AVAILABLE
        if zbar.ORIENTATION_AVAILABLE:
            assert rotated["orientation"] == "RIGHT"
            assert rotated["orientation_degrees"] == 90
            corners = np.asarray(rotated["corners"])
            assert corners[1, 1] > corners[0, 1]
        else:
            assert rotated["orientation"] is None and rotated["orientation_degrees"] is None
        retail = graph.blocks["upca"].last_result.outputs
        assert retail["count"] == 1
        assert retail["codes"][0]["text"] == "036000291452"
        assert retail["codes"][0]["symbology"] == "UPCA"
        provenance = result.payloads["codes"]
        assert provenance["ticket"]["value"] == "barcode_chart.png"
        assert provenance["spatial"]["root_id"] == "source:image"
        objects = result.drawings["decoded codes"].objects
        outlines = [obj.points for obj in objects if obj.kind == "polyline"]
        assert tuple(map(tuple, rotated["polygon"])) in outlines
        assert graph.blocks["filmstrip"].last_result.passed
    finally:
        graph.close()


def test_mask_selection_and_minimum_read_count(zbar):
    image = cv2.imread(str(EXAMPLE / "assets/barcode_chart.png"), cv2.IMREAD_GRAYSCALE)
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask[:230, :270] = 255
    block = ReadZBarBarcode(parameters={"minimum_reads": 2})
    result = block.execute({"image": image, "mask": mask})
    assert result and not result.passed, block.error
    assert [code["text"] for code in result.outputs["codes"]] == ["ZBAR-QR-42"]
    assert result.fail_reasons[0]["code"] == "code_read_count_below_minimum"
    empty = block.execute({"image": image, "mask": np.zeros_like(mask)})
    assert empty and not empty.passed and empty.outputs["count"] == 0


def test_binary_payload_preserves_exact_bytes_returned_by_zbar(zbar):
    zxing = pytest.importorskip("zxingcpp")
    payload = bytes([0, 1, 65, 127, 128, 255])
    symbol = zxing.create_barcode(payload, zxing.BarcodeFormat.QRCode)
    image = np.asarray(zxing.write_barcode_to_image(symbol, scale=7))
    (native,) = zbar.decode(image, symbols=[zbar.ZBarSymbol.QRCODE])
    block = ReadZBarBarcode(parameters={"format": "QRCODE"})
    result = block.execute({"image": image})
    assert result and result.passed, block.error
    (code,) = result.outputs["codes"]
    assert bytes.fromhex(code["bytes_hex"]) == native.data
    assert code["polygon"] == [list(point) for point in native.polygon]
    assert code["text"] == native.data.decode("utf-8", errors="backslashreplace")


@pytest.mark.parametrize("orientation", ["UNKNOWN", None])
def test_partial_geometry_and_unknown_orientation_yield_no_false_pose_axes(orientation):
    decoded = SimpleNamespace(
        data=b"\xffABC",
        type="CODE128",
        polygon=[(10, 20), (60, 20)],
        quality=-1,
        orientation=orientation,
    )
    code = _record(decoded)
    assert code["text"] == "\\xffABC" and code["bytes_hex"] == "ff414243"
    assert code["orientation_degrees"] is None and code["quality"] == -1
    objects = code_graphics(code, (0, 1, 2, 3))
    assert [obj.kind for obj in objects] == ["polyline", "label"]
    assert not objects[0].closed


def test_backend_library_failure_reports_installation_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyzbar", None)
    block = ReadZBarBarcode()
    assert block.execute({"image": np.zeros((30, 40), np.uint8)}) is None
    assert "pip install" in block.error and "native library" in block.error
