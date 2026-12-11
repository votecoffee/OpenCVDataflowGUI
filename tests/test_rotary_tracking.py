"""Verify wraparound, loss/reseed and copyable rotary state."""

import numpy as np
import pytest

from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.rotary_tracking import TrackRotaryAngle
from opencv_dataflow.tickets import TicketClock


def update(tracker, angle, **extra):
    result = tracker.execute({"image": np.zeros((64, 64), np.uint8), "observation": angle, **extra})
    assert result is not None, tracker.error
    return result.outputs


@pytest.mark.parametrize(("period", "start"), [("360", 356), ("180", 176)])
def test_rotary_angle_crosses_the_wrap_and_copies_predictive_state(period, start):
    tool = TrackRotaryAngle(parameters={"observation_format": "angle_degrees",
                                        "period": period, "initial_velocity_deg_s": 80.0})
    assert not update(tool, None)["ready"]
    assert not update(tool, start)["ready"]
    current = update(tool, 4)
    assert current["angle_degrees"] == pytest.approx(4)
    assert current["velocity_deg_s"] == pytest.approx(80)
    assert current["report"]["unwrapped_degrees"] == pytest.approx(int(period) + 4)
    assert current["forecast_angle_degrees"] == pytest.approx(12)
    clone = TrackRotaryAngle(parameters=tool.parameters)
    clone.copy_runtime_from(tool)
    for tracker in (tool, clone):
        simulated_gap = update(tracker, [], dt=0.2)
        assert simulated_gap["angle_degrees"] == pytest.approx(20)
        assert simulated_gap["forecast_angle_degrees"] == pytest.approx(36)
        assert simulated_gap["report"]["mode"] == "missing"


def test_outlier_uses_prediction_until_limit_and_fresh_seed_restarts_warmup():
    tool = TrackRotaryAngle(parameters={
        "observation_format": "angle_degrees", "initial_velocity_deg_s": 100.0,
        "max_missed": 1, "maximum_innovation_degrees": 30,
    })
    update(tool, 350)
    assert update(tool, 0)["ready"]
    rejected = update(tool, 150)
    assert rejected["report"]["mode"] == "outlier"
    assert rejected["angle_degrees"] == pytest.approx(10)
    lost = update(tool, None)
    assert lost["status"]["mode"] == "lost" and lost["angle_degrees"] is NO_VALUE
    assert not tool.current_emissions.get("pose")
    assert not update(tool, 212)["ready"]
    assert update(tool, 222)["angle_degrees"] == pytest.approx(222)
    reset = update(tool, 47, reset=True)
    assert not reset["ready"] and reset["status"]["mode"] == "initialized"


def test_centroid_uses_image_coordinates_and_output_pose_keeps_the_ticket():
    tool = TrackRotaryAngle(parameters={"pivot": [32, 32], "warmup": 1})
    tool.exposed_outputs.append("result_graphics")
    clock = TicketClock()
    context = {"spatial": frame((64, 64), "grid"), "ticket": clock.issue("camera")}
    image = ValuePacket(np.zeros((64, 64), np.uint8), context)
    observation = ValuePacket([[32, 12]], context)
    result = tool.execute({"image": image, "observation": observation})
    assert result.outputs["angle_degrees"] == pytest.approx(90)
    assert result.outputs["pose"]["origin"] == [32, 32]
    assert result.outputs["pose"]["angle_degrees"] == pytest.approx(90)
    (layer,) = result.outputs["result_graphics"].layers
    assert layer.payload["ticket"] == context["ticket"]
    assert len(layer.objects) == 4
    other = ValuePacket(observation.value, {**context, "ticket": clock.issue("camera")})
    assert tool.execute({"image": image, "observation": other}) is None
    assert "same ticket" in tool.error
