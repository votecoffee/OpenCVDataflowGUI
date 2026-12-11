import cv2
import numpy as np
import pytest

from opencv_dataflow.annotation import AnnotationLayer
from opencv_dataflow.graphics_layers import RESULT_GRAPHICS
from opencv_dataflow.overlay_graphics import OverlayResultGraphics
from opencv_dataflow.payloads import ValuePacket, frame, moved_payload
from opencv_dataflow.tickets import TicketClock


def test_ellipse_sector_tracks_source_geometry_into_a_16_bit_crop():
    context = {"spatial": frame([96, 72], "reference")}
    image = np.zeros((72, 96), np.uint16)
    annotate = AnnotationLayer(parameters={
        "shape": "ellipse", "origin": [44, 34], "ellipse_radius_x": 15, "ellipse_radius_y": 8,
        "ellipse_rotation_degrees": 90, "ellipse_start_degrees": 0, "ellipse_sweep_degrees": 90,
        "filled": True, "color_rgb": [220, 90, 36],
    })
    result = annotate.execute({"image": ValuePacket(image, context)})
    graphics = result.outputs[RESULT_GRAPHICS]
    sector = graphics.layers[0].objects[0]
    assert sector.kind == "filled_polygon" and sector.closed
    np.testing.assert_allclose([sector.points[i] for i in (0, 1, -1)],
                               [[44, 34], [44, 49], [36, 34]])
    crop = image[30:55, 32:53]
    crop_context = moved_payload(context, np.float64([[1, 0, 32], [0, 1, 30], [0, 0, 1]]), [21, 25])
    drawn = OverlayResultGraphics().execute({
        "image": ValuePacket(crop, crop_context), "graphics_1": graphics,
    }).outputs["image"]
    assert drawn.dtype == np.uint16
    np.testing.assert_array_equal(drawn[9, 9], [36 * 257, 90 * 257, 220 * 257])
    assert not drawn[9, 15].any()
    assert not image.any()


def test_paths_accept_wired_vertices_and_reject_bad_geometry_or_frame():
    context = {"spatial": frame([30, 30], "reference")}
    vertices = [[1, 2], [9, 3], [5, 11], [4, 6]]
    inputs = {
        "image": ValuePacket(np.zeros((30, 30), np.uint8), context),
        "points": ValuePacket(vertices, context),
    }
    for shape, expected in (("polyline", "polyline"), ("polygon", "filled_polygon")):
        annotate = AnnotationLayer(parameters={"shape": shape, "filled": True})
        result = annotate.execute(inputs)
        item = result.outputs[RESULT_GRAPHICS].layers[0].objects[0]
        assert item.kind == expected
        assert item.points == tuple(tuple(xy) for xy in vertices)
        assert item.closed is (shape == "polygon")

    assert annotate.execute({**inputs, "points": ValuePacket(vertices[:2], context)}) is None
    assert "3 to 4096 vertices" in annotate.error
    foreign = {"spatial": frame([30, 30], "other")}
    assert annotate.execute({**inputs, "points": ValuePacket(vertices, foreign)}) is None
    assert "Transform annotation points" in annotate.error
    annotate.parameters["vertices"] = vertices * 1025
    assert annotate.execute({"image": inputs["image"]}) is None
    assert annotate.error_kind == "invalid"


@pytest.mark.parametrize("shape", ("arrow", "marker"))
def test_arrow_and_marker_controls_match_opencv(shape):
    context = {"spatial": frame([96, 72], "reference"), "ticket": TicketClock().issue("reference")}
    image = np.full((72, 96, 3), 20, np.uint8)
    packet = ValuePacket(image, context)
    annotate = AnnotationLayer(parameters={
        "shape": shape, "origin": [30, 29], "end": [82, 49], "arrow_tip_fraction": 0.22,
        "marker_type": "diamond", "marker_size": 21, "line_type": "antialiased",
        "color_rgb": [206, 147, 76], "thickness": 3,
    })
    graphics = annotate.execute({"image": packet}).outputs[RESULT_GRAPHICS]
    assert graphics.layers[0].payload["ticket"] == context["ticket"]
    annotated = OverlayResultGraphics().execute({
        "image": packet, "graphics_1": graphics,
    }).outputs["image"]
    expected = image.copy()
    color = (76, 147, 206)
    if shape == "arrow":
        cv2.arrowedLine(expected, (30, 29), (82, 49), color, 3, cv2.LINE_AA, tipLength=0.22)
    else:
        cv2.drawMarker(expected, (30, 29), color, cv2.MARKER_DIAMOND, 21, 3, cv2.LINE_AA)
    np.testing.assert_array_equal(annotated, expected)
