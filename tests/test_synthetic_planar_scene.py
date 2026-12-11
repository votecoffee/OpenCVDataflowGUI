import cv2
import numpy as np

from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import NO_VALUE, metadata
from opencv_dataflow.synthetic_planar_scene import SyntheticPlanarScene


def test_planar_scene_projects_texture_and_reports_clipped_footprint():
    bg = ImageArray(np.full((48, 64, 3), (10, 20, 30), np.uint8), "rgb")
    texture = np.full((12, 20), 180, np.uint8)
    source = SyntheticPlanarScene(
        block_id="scene",
        parameters={
            "travel_x": 25.0, "travel_y": 0.0, "rotation_degrees": 0.0,
            "scale_amplitude": 0.0, "keystone": 0.0, "noise_sigma": 0.0,
        },
    )
    result = source.execute({"background": bg, "target": texture})
    image, mask = result.outputs["image"], result.outputs["foreground_mask"]
    expected = np.zeros((48, 64), np.uint8)
    expected[18:30, 47:] = 255

    np.testing.assert_array_equal(mask, expected)
    assert np.all(image[mask == 0] == (30, 20, 10))
    assert np.all(image[mask != 0] == 180)
    assert np.all(bg == (10, 20, 30))
    transform = result.outputs["transform"]
    assert transform["source_size"] == [20, 12]
    assert transform["target_size"] == [64, 48]
    np.testing.assert_allclose(
        transform["source_to_target"], [[1, 0, 47], [0, 1, 18], [0, 0, 1]], atol=1e-12
    )
    assert result.outputs["info"]["visible_pixels"] == 12 * 17
    assert metadata(image)["spatial"] == metadata(mask)["spatial"]
    assert metadata(image)["ticket"] == metadata(mask)["ticket"] == result.outputs["ticket"]


def test_planar_scene_repeats_samples_and_advances_loop_time():
    source = SyntheticPlanarScene(parameters={"frame_count": 3, "cycle_frames": 4})
    results = [source.execute({}).outputs for _ in range(3)]
    assert source.exhausted
    assert all(value is NO_VALUE for value in source.execute({}).outputs.values())

    middle = results[1]
    transform = np.array(middle["transform"]["source_to_target"])
    assert abs(transform[2, 1]) > 1e-5
    width, height = middle["transform"]["source_size"]
    corners = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])
    np.testing.assert_allclose(
        cv2.perspectiveTransform(corners, transform)[0], middle["info"]["target_corners_xy"],
        atol=1e-5,
    )

    source.configure_replay("loop", rewind=True)
    loop = [source.execute({}).outputs for _ in range(4)]
    assert [frame["frame_index"] for frame in loop] == [0, 1, 2, 0]
    for name in ("image", "foreground_mask"):
        np.testing.assert_array_equal(loop[3][name], loop[0][name])
        np.testing.assert_array_equal(loop[0][name], results[0][name])
    assert loop[0]["ticket"] != loop[3]["ticket"]
    assert loop[3]["info"]["loop_index"] == 1
    assert metadata(loop[3]["image"])["video_frame"]["timestamp_ms"] == 150.0
    assert not source.exhausted


def test_planar_scene_cancellation_and_parameter_changes_preserve_cursor_rules():
    source = SyntheticPlanarScene(parameters={"frame_count": 1})
    assert source.execute({}, cancelled=lambda: True).outputs["image"] is NO_VALUE
    assert source.execute({}).outputs["frame_index"] == 0
    assert source.exhausted

    source.parameters.update(width=8192, height=8192)
    assert source.execute({}) is None
    assert source.error_kind == "invalid"
    assert "2,097,152" in source.error

    source.parameters.update(width=20, height=16)
    assert not source.exhausted
    result = source.execute({})
    assert result.outputs["frame_index"] == 0
    assert result.outputs["image"].shape == (16, 20, 3)
    assert source.exhausted
