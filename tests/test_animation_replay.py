"""Bounded animation replay, native duration pacing, cancellation and source tickets."""

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.paced_video import MediaPacer


class Clock:
    def __init__(self):
        self.now = 0.0

    def advance(self, seconds):
        self.now += seconds


def make_file(path, values=(40, 100, 185)):
    frames = [np.full((12, 24, 3), value, np.uint8) for value in values]
    animation = cv2.Animation()
    animation.frames = frames
    animation.durations = [70, 180, 120]
    animation.loop_count = 2
    options = [cv2.IMWRITE_WEBP_QUALITY, 101] if path.suffix == ".webp" else []
    assert cv2.imwriteanimation(str(path), animation, options)
    return frames


def source(path, clock, **parameters):
    block = builtin_registry().create(
        "input.paced_animation_file", parameters={"path": str(path), **parameters}
    )
    block._pacer = MediaPacer(lambda: clock.now, clock.advance)
    return block


def test_variable_animation_durations_include_entire_loop_boundary(tmp_path):
    path = tmp_path / "café.webp"
    frames = make_file(tmp_path / "encoded.webp")
    (tmp_path / "encoded.webp").rename(path)
    clock = Clock()
    replay = source(path, clock, repeat="loop")
    starts, times, tickets, indexes = [], [], [], []
    for i in range(5):
        result = replay.execute({})
        assert result is not None, replay.error
        info = result.outputs["info"]
        np.testing.assert_array_equal(result.outputs["image"], frames[i % 3])
        starts.append(result.outputs["cycle_start"])
        times.append(clock.now)
        tickets.append(result.payloads["image"]["ticket"])
        indexes.append(info["frame_index"])
        assert info["file_loop_count"] == 2
        assert info["duration_ms"] == [70, 180, 120][i % 3]
        assert info["playback"]["cycle"] == i // 3
        assert result.payloads["image"]["animation_frame"] == info
    assert times == pytest.approx([0, 0.070, 0.250, 0.370, 0.440])
    assert starts == [True, False, False, True, False]
    assert indexes == [0, 1, 2, 0, 1]
    assert tickets[0]["value"] == tickets[3]["value"] == "café.webp#000000"
    assert len({ticket["session"] for ticket in tickets}) == 5
    replay.close()


def test_stop_mid_wait_has_no_ticket_and_resumes_same_frame(tmp_path):
    path = tmp_path / "paced.webp"
    make_file(path)
    clock = Clock()
    replay = source(path, clock, start_frame=1, frame_count=2, speed=2.0)
    first = replay.execute({})
    assert first.outputs["info"]["frame_index"] == 1
    stopped = replay.execute({}, cancelled=lambda: clock.now >= 0.02)
    assert stopped is not None and not any(replay.current_emissions.values())
    assert not replay.exhausted
    result = replay.execute({})
    assert result.outputs["info"]["frame_index"] == 2
    assert result.outputs["info"]["playback"]["interval_ms"] == 180
    assert clock.now == pytest.approx(0.090)
    assert replay.exhausted
    assert replay.execute({}) is not None and not any(replay.current_emissions.values())


def test_resume_a_copied_cursor_rejects_changed_file_until_rewind(tmp_path):
    path = tmp_path / "paced.webp"
    make_file(path)
    clock = Clock()
    replay = source(path, clock)
    assert replay.execute({}).outputs["info"]["frame_index"] == 0
    clone = source(path, clock)
    clone.copy_runtime_from(replay)
    modified = make_file(path, values=(220, 120, 20))
    assert clone.execute({}) is None
    assert "Animation changed during playback" in clone.error
    assert not clone.current_emissions
    clone.configure_replay("stop", rewind=True)
    np.testing.assert_array_equal(clone.execute({}).outputs["image"], modified[0])
    replay.close()
    clone.close()

@pytest.mark.parametrize("suffix", [".png", ".gif"])
def test_paced_png_and_gif_follow_native_frame_order(tmp_path, suffix):
    path = tmp_path / ("motion" + suffix)
    make_file(path)
    loaded, animation = cv2.imreadanimation(str(path))
    assert loaded
    clock = Clock()
    replay = source(path, clock)
    times = []
    for index, expected in enumerate(animation.frames):
        result = replay.execute({})
        assert result is not None, replay.error
        assert result.outputs["info"]["frame_index"] == index
        np.testing.assert_array_equal(result.outputs["image"], expected)
        times.append(clock.now)
    assert times == pytest.approx([0, 0.070, 0.250])
    assert replay.exhausted
