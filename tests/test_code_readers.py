"""Exercise native code readers with generated linear and matrix symbols."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.graphics_layers import RESULT_GRAPHICS
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame


@pytest.mark.parametrize("mode", ["multi", "single"])
def test_qr_decode_and_mask(mode):
    reader = builtin_registry().create("inspect.read_qr", parameters={"mode": mode})
    qr = cv2.QRCodeEncoder_create().encode("dataflow-42")
    image = np.pad(np.repeat(np.repeat(qr, 8, axis=0), 8, axis=1), 24, constant_values=255)
    spatial = frame(image.shape[::-1], "camera")
    result = reader.execute({"image": ValuePacket(image, {"spatial": spatial})})
    assert result.passed
    assert result.outputs["count"] == 1
    code = result.outputs["codes"][0]
    assert (code["text"], code["symbology"]) == ("dataflow-42", "QR_CODE")
    assert np.asarray(code["corners"]).shape == (4, 2)
    assert np.allclose(code["center"], np.asarray(image.shape[::-1]) / 2, atol=2)
    assert result.outputs["overlay"].shape == (*image.shape, 3)
    rectified = result.outputs["rectified"]
    assert rectified.ndim == 2 and rectified.shape[0] == rectified.shape[1]
    border = (qr.shape[0] - rectified.shape[0]) // 2
    np.testing.assert_array_equal(rectified, qr[border:-border, border:-border])
    module_grid = result.payloads["rectified"]["spatial"]
    assert module_grid["root_id"] != spatial["root_id"]
    assert module_grid["image_size"] == list(rectified.shape[::-1])
    outline, axis_x, axis_y, label = result.drawings["decoded codes"].objects
    assert outline.closed
    assert axis_x.kind == axis_y.kind == "arrow"
    assert label.kind == "label" and label.text == code["text"]
    assert not reader.execute({"image": image, "mask": np.zeros_like(image)}).passed
    blank = reader.execute({"image": np.full_like(image, 255)})
    assert not blank.passed
    assert blank.fail_reasons[0]["code"] == "code_read_count_below_minimum"
    assert blank.outputs["rectified"] is NO_VALUE


def test_qr_multiple_symbols_keep_all_reads_and_withhold_single_rectified_image():
    scene = np.full((260, 490), 255, np.uint8)
    for x, text in [(25, "LEFT-42"), (270, "RIGHT-07")]:
        matrix = cv2.QRCodeEncoder_create().encode(text)
        qr = cv2.resize(matrix, None, fx=7, fy=7, interpolation=cv2.INTER_NEAREST)
        h, w = qr.shape
        scene[35 : 35 + h, x : x + w] = qr
    reader = builtin_registry().create("inspect.read_qr")
    result = reader.execute({"image": scene})
    assert result is not None, reader.error
    assert {code["text"] for code in result.outputs["codes"]} == {"LEFT-42", "RIGHT-07"}
    assert result.outputs["rectified"] is NO_VALUE


def ean13(check_digit, module_width):
    # 5901234123457, left digits use L/G/G/L/L/G for leading digit 5.
    modules = (
        "101"
        "0001011"
        "0100111"
        "0110011"
        "0010011"
        "0111101"
        "0011101"
        "01010"
        "1100110"
        "1101100"
        "1000010"
        "1011100"
        "1001110" + {"7": "1000100", "8": "1001000"}[check_digit] + "101"
    )
    row = np.repeat(np.array([0 if bit == "1" else 255 for bit in modules], np.uint8), module_width)
    return np.pad(np.tile(row, (120, 1)), ((100, 100), (80, 80)), constant_values=255)


def test_ean13_decode_with_geometry():
    image = ean13("7", 2)
    reader = builtin_registry().create("inspect.read_barcode", parameters={"draw_overlay": False})
    reader.exposed_outputs.append(RESULT_GRAPHICS)
    reader.set_graphics_mode("off")
    result = reader.execute({"image": image})
    assert result is not None, reader.error
    assert result.passed, result.message
    assert result.outputs["count"] == 1
    assert result.outputs["overlay"] is NO_VALUE
    layers = result.outputs[RESULT_GRAPHICS].layers
    assert len(layers) == 1 and layers[0].objects[0].closed
    _, axis_x, axis_y, label = layers[0].objects
    assert label.text == "5901234123457"
    assert abs(axis_x.points[1][0] - axis_x.points[0][0]) > 40
    assert abs(axis_y.points[1][1] - axis_y.points[0][1]) > 25
    assert not result.graphics
    code = result.outputs["codes"][0]
    assert code["text"] == "5901234123457"
    assert code["symbology"] == "EAN_13"
    assert np.asarray(code["corners"]).shape == (4, 2)


def test_zxing_decodes_mixed_symbols_and_respects_region():
    zxing = pytest.importorskip("zxingcpp")
    matrix = np.asarray(
        zxing.write_barcode_to_image(
            zxing.create_barcode("LOT-0042", zxing.BarcodeFormat.DataMatrix), scale=6
        )
    )
    linear = np.asarray(
        zxing.write_barcode_to_image(
            zxing.create_barcode("SERIAL42", zxing.BarcodeFormat.Code128), scale=3
        )
    )
    h, w = matrix.shape
    rows, cols = linear.shape
    scene = np.full((max(h, rows) + 40, w + cols + 80), 255, np.uint8)
    scene[20 : 20 + h, 20 : 20 + w] = matrix
    scene[20 : 20 + rows, 60 + w : 60 + w + cols] = linear
    block = builtin_registry().create("inspect.read_zxing", parameters={"format": "AllReadable"})
    result = block.execute({"image": scene})
    assert result is not None, block.error
    assert {(c["text"], c["symbology"]) for c in result.outputs["codes"]} == {
        ("LOT-0042", "DataMatrix"),
        ("SERIAL42", "Code128"),
    }
    selection = np.zeros_like(scene)
    selection[:, : w + 40] = 255
    filtered = block.execute({"image": scene, "mask": selection})
    assert filtered.outputs["count"] == 1
    code = filtered.outputs["codes"][0]
    assert code["text"] == "LOT-0042"
    assert code["bytes_hex"] == b"LOT-0042".hex()
    np.testing.assert_allclose(code["center"], [20 + w / 2, 20 + h / 2], atol=1)


def test_zxing_tiles_keep_separate_symbols_with_the_same_payload():
    zxing = pytest.importorskip("zxingcpp")
    symbol = zxing.create_barcode("REPEATED-LOT", zxing.BarcodeFormat.DataMatrix)
    matrix = np.asarray(zxing.write_barcode_to_image(symbol, scale=6))
    height, width = matrix.shape
    x_offsets = (30, width + 109)
    image = np.full((height + 90, 2 * width + 150), 255, np.uint8)
    for left in x_offsets:
        image[30:30 + height, left:left + width] = matrix
    block = builtin_registry().create(
        "inspect.read_zxing", parameters={"tile_columns": 3, "tile_margin": 72}
    )

    result = block.execute({"image": image})
    assert result is not None, block.error
    assert [code["text"] for code in result.outputs["codes"]] == ["REPEATED-LOT"] * 2
    centers = sorted(code["center"] for code in result.outputs["codes"])
    np.testing.assert_allclose(
        centers, [[left + width / 2, 30 + height / 2] for left in x_offsets], atol=1,
    )

    report = result.outputs["search_report"]
    assert report["whole_frame_reads"] == 2
    assert report["tile_reads"] == 0
    assert report["suppressed_tile_repeats"] >= 2
    assert report["whole_frame_pixels"] == image.size
    assert report["tiles_scanned"] == 3
    assert report["tile_pixels"] > image.size

    block.parameters.update(tile_margin=0, draw_overlay=False)
    block.set_graphics_mode("off")
    mask = np.zeros_like(image)
    mask[:, x_offsets[1]:] = 255
    selected = block.execute({"image": image, "mask": mask})
    assert selected.outputs["count"] == 1
    np.testing.assert_allclose(selected.outputs["codes"][0]["center"], centers[1], atol=1)
    selected_report = selected.outputs["search_report"]
    assert 0 < selected_report["tiles_scanned"] < report["tiles_scanned"]
    assert selected_report["tile_pixels"] < image.size
    assert not selected.drawings

    empty = block.execute({"image": image, "mask": np.zeros_like(image)})
    assert empty.outputs["count"] == 0
    assert empty.outputs["search_report"] == dict.fromkeys(report, 0)


def test_zxing_reads_gs1_and_keeps_checksum_errors_out_of_codes():
    zxing = pytest.importorskip("zxingcpp")
    text = "(01)09506000134352(10)LOT0042"
    code = zxing.create_barcode(text, zxing.BarcodeFormat.DataMatrix, gs1=True)
    image = np.asarray(zxing.write_barcode_to_image(code, scale=5))
    block = builtin_registry().create("inspect.read_zxing")
    result = block.execute({"image": image})
    assert result is not None, block.error
    item = result.outputs["codes"][0]
    assert item["text"] == text
    assert item["content_type"] == "GS1"
    assert item["symbology_identifier"] == "]d2"
    block.parameters.update(format="EAN13", report_decode_errors=True)
    invalid = block.execute({"image": ean13("8", 4)})
    assert invalid is not None, block.error
    assert not invalid.passed
    assert invalid.outputs["codes"] == []
    assert "ChecksumError" in invalid.outputs["errors"][0]["error"]


@pytest.mark.local_examples
def test_zxing_example_verifies_ticketed_lot_code():
    pytest.importorskip("zxingcpp")
    project = (
        Path(__file__).resolve().parents[1]
        / "examples/applications/datamatrix_reading/synthetic_lot.json"
    )
    graph = Graph.load(project, builtin_registry())
    try:
        graph.run()
        verifier = graph.blocks["verify"]
        assert verifier.state == "pass", verifier.error
        assert verifier.last_result.outputs["matches"] == ["LOT-0042"]
        assert verifier.last_result.payloads["matches"]["ticket"]["value"] == "datamatrix_lot.png"
    finally:
        graph.close()


def _barcode_photo_matches(annotations, reads, scale):
    expected = [cv2.convexHull(np.asarray(item["corners"], np.float32)) for item in annotations]
    actual = [
        cv2.convexHull((np.asarray(code["corners"], np.float32) + .5) / scale - .5)
        for code in reads
    ]
    pairs = []
    for i, target in enumerate(expected):
        for j, observed in enumerate(actual):
            if annotations[i]["text"] != reads[j]["text"]:
                continue
            intersection, _ = cv2.intersectConvexConvex(target, observed)
            union = cv2.contourArea(target) + cv2.contourArea(observed) - intersection
            if union > 0 and intersection / union >= .5:
                pairs.append((intersection / union, i, j))
    targets, observations = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in targets and j not in observations:
            targets.add(i)
            observations.add(j)
    return {
        "reads": len(reads),
        "matched": len(targets),
        "missing": len(expected) - len(targets),
        "unpaired": len(reads) - len(observations),
    }


@pytest.mark.local_examples
def test_photographed_datamatrix_resolution_and_guided_recovery(tmp_path):
    pytest.importorskip("zxingcpp")
    case = Path(__file__).resolve().parents[1] / "examples/applications/datamatrix_reading"
    provenance = json.loads((case / "photo_annotations.json").read_bytes())
    same_decoder = version("zxing-cpp") == provenance["decoder_version"]
    with_path = tmp_path / "relocated.json"
    registry = builtin_registry()
    original = Graph.load(case / "project.json", registry)
    try:
        original.save(with_path)
    finally:
        original.close()
    graph = Graph.load(with_path, registry)
    graph.filmstrip_enabled = True
    try:
        for row in provenance["cases"]:
            name = row["file"]
            photo = case / "assets" / name
            assert hashlib.sha256(photo.read_bytes()).hexdigest() == row["sha256"]
            graph.run()
            full_codes = graph.blocks["full"].last_result.outputs["codes"]
            combined = graph.blocks["tiled"].last_result
            tiled_codes = combined.outputs["codes"]
            assert tiled_codes[:len(full_codes)] == full_codes
            recovered = tiled_codes[len(full_codes):]
            stats = combined.outputs["search_report"]
            assert stats["whole_frame_reads"] == len(full_codes)
            assert stats["tile_reads"] == len(recovered)
            assert stats["tiles_scanned"] == 16
            assert stats["tile_pixels"] == 8_135_424
            assert stats["whole_frame_pixels"] == 4_320_000
            assert combined.payloads["search_report"]["ticket"]["value"] == name
            assert all("recovery_tile" in item for item in recovered)
            assert all("recovery_tile" not in item for item in full_codes)
            assert ("tile recoveries" in combined.drawings) == bool(recovered)
            if recovered:
                outlines = [
                    graphic for graphic in combined.drawings["tile recoveries"].objects
                    if graphic.kind == "polyline"
                ]
                assert len(outlines) == len(recovered)
                assert all(graphic.color == (0, 190, 255) for graphic in outlines)
            for key, scale in [("full", 1), ("reduced", 7 / 12), ("tiled", 1)]:
                tool = graph.blocks[key]
                assert tool.state == "pass", tool.error
                output = tool.last_result
                assert output.payloads["codes"]["ticket"]["value"] == name
                assert all(code["symbology"] == "DataMatrix" for code in output.outputs["codes"])
                actual = _barcode_photo_matches(
                    row["annotations"], output.outputs["codes"], scale,
                )
                assert actual["matched"] > 0
                if same_decoder:
                    assert actual == row["replay"][key]
            assert np.any(
                graph.blocks["tiled"].last_result.outputs["overlay"]
                != graph.blocks["tiled"].last_inputs["image"]
            )
        assert graph.sources_exhausted()
        assert [item["ticket"]["value"] for item in graph.filmstrip.snapshot()] == [
            row["file"] for row in provenance["cases"]
        ]
        assert all(item["override"] is not None for item in graph.filmstrip.snapshot())
    finally:
        graph.close()

    graph = Graph.load(case / "guided_read.json", registry)
    try:
        graph.run()
        verifier = graph.blocks["verify"]
        expected = provenance["guided_target"]
        assert verifier.state == "pass", verifier.error
        assert verifier.last_result.outputs["matches"] == [expected["text"]]
        assert verifier.last_result.payloads["matches"]["ticket"]["value"] == expected["file"]
        if same_decoder:
            original_reads = graph.blocks["full"].last_result.outputs["codes"]
            assert expected["text"] not in {code["text"] for code in original_reads}
    finally:
        graph.close()

@pytest.mark.local_examples
@pytest.mark.parametrize("isolated", [False, True])
def test_shipping_label_examples_match_dynamsoft_annotations(isolated, tmp_path, monkeypatch):
    pytest.importorskip("zxingcpp")
    root = Path(__file__).resolve().parents[1] / "examples/applications/shipping_label_barcodes"
    expected = json.loads((root / "expected_reads.json").read_bytes())
    if isolated:
        project = "maxicode_crop.json"
        symbology = "MaxiCode"
        crop = expected["maxicode_crop"]
        cases = [(crop["file"], [crop["text"]])]
    else:
        project = "project.json"
        symbology = "Code128"
        cases = [(row["file"], row["code128"]) for row in expected["code128_replay"]]
    monkeypatch.chdir(tmp_path)
    graph = Graph.load(root / project, builtin_registry())
    graph.filmstrip_enabled = True
    try:
        reader = graph.blocks["read"]
        for filename, texts in cases:
            graph.run()
            assert reader.state == "pass", reader.error
            result = reader.last_result
            assert result.outputs["count"] == len(texts)
            assert sorted(code["text"] for code in result.outputs["codes"]) == texts
            assert {code["symbology"] for code in result.outputs["codes"]} == {symbology}
            assert result.payloads["codes"]["ticket"]["value"] == filename
            assert np.any(result.outputs["overlay"] != reader.last_inputs["image"])
        assert isolated or graph.sources_exhausted()
        rows = graph.filmstrip.snapshot()
        assert [row["ticket"]["value"] for row in rows] == [filename for filename, _ in cases]
        assert all(row["override"] is not None for row in rows)
    finally:
        graph.close()


def test_buffered_barcode_filmstrip_reprojects_each_ticket_and_updates_popout(app, tmp_path):
    from opencv_dataflow.filmstrip_viewer import FilmstripViewer
    from opencv_dataflow.toolblocks import encapsulate

    texts = ["lot-001", "lot-002"]
    files = []
    for text in texts:
        code = cv2.QRCodeEncoder_create().encode(text)
        image = np.pad(np.repeat(np.repeat(code, 8, axis=0), 8, axis=1), 50, constant_values=255)
        path = tmp_path / f"{text}.png"
        assert cv2.imwrite(str(path), image)
        files.append(str(path))

    registry = builtin_registry()
    graph = Graph()
    graph.filmstrip_enabled = True
    source = graph.add(registry.create("input.file", parameters={
        "source_mode": "files", "paths": files, "color_format": "gray",
    }))
    batch = graph.add(registry.create("flow.batch", parameters={"size": 2}))
    serial = graph.add(registry.create("flow.unbatch"))
    crop = graph.add(registry.create("cv.crop", parameters={"x": 24, "y": 30}))
    reader = graph.add(registry.create("inspect.read_qr", parameters={"mode": "single"}))
    graph.connect(source.id, "image", batch.id, "item_1")
    graph.connect(batch.id, "group", serial.id, "group")
    graph.connect(serial.id, "value", crop.id, "image")
    graph.connect(crop.id, "image", reader.id, "image")
    encapsulate(graph, [crop.id, reader.id], "Read cropped QR code", registry)

    viewer = FilmstripViewer(lambda: graph.filmstrip)
    try:
        graph.run()
        viewer.refresh()
        viewer.open_image(viewer.items.item(0))
        dialog = viewer.popout
        assert "with result graphics" not in dialog.source_label.text()
        dialog.view.actual_size()

        graph.run()
        viewer.refresh()
        rows = graph.filmstrip.snapshot()
        assert [row["state"] for row in rows] == ["pass", "pass"]
        assert viewer.popout is dialog
        assert "Reloaded source image with result graphics" in dialog.source_label.text()
        assert dialog.view.transform().m11() == 1
        for row, text in zip(rows, texts, strict=True):
            assert row["thumbnail"] != row["source_thumbnail"]
            (layer, _), = row["layers"].values()
            outline, axis_x, axis_y, label = layer.objects
            assert (axis_x.kind, axis_y.kind, label.kind, label.text) == (
                "arrow", "arrow", "label", text
            )
            assert axis_x.points[0] == axis_y.points[0]
            x, y = np.rint(outline.points[0]).astype(int) + [24, 30]
            if row is rows[0]:
                image = dialog.view.image_item.pixmap().toImage()
                assert image.width() > 160
                pixel = image.pixelColor(int(x), int(y))
                assert pixel.green() > pixel.red() > pixel.blue()

        dialog.close()
        Path(files[0]).unlink()
        viewer.open_image(viewer.items.item(0))
        assert "Captured thumbnail with result graphics" in viewer.popout.source_label.text()
        assert viewer.popout.view.image_item.pixmap().height() == 100
    finally:
        if viewer.popout is not None:
            viewer.popout.close()
        viewer.close()
        graph.close()
