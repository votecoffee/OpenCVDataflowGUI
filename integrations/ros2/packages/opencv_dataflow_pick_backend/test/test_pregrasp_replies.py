from types import SimpleNamespace

import pytest

from opencv_dataflow_pick_backend.worker import PregraspRejection, operation_error, waypoint_joints


@pytest.mark.parametrize("code", ["pregrasp_no_ik", "pregrasp_no_path", "pregrasp_sample_collision"])
def test_confirmed_rejections_have_distinct_nonheld_reply_codes(code):
    error = PregraspRejection(code, "Confirmed candidate rejection")
    assert operation_error(error, held=False) == dict(
        status="error", reason="Confirmed candidate rejection", held=False, error_code=code,
    )
    assert operation_error(error, held=True) == dict(
        status="error", reason="Confirmed candidate rejection", held=True,
    )


def test_generic_errors_do_not_allow_ranked_fallback():
    error = TimeoutError("Service reply missing")
    for held in (True, False):
        assert operation_error(error, held=held) == dict(
            status="error", reason="Service reply missing", held=held,
        )


def test_approach_waypoint_uses_name_order_and_requires_every_arm_joint():
    path = SimpleNamespace(joint_names=["b", "a"],
                           points=[SimpleNamespace(positions=[.2, .1])])
    assert waypoint_joints(path, ("finger", "a", "b"), -1, ("a", "b")) == {"a": .1, "b": .2}
    with pytest.raises(ValueError, match="finite waypoint"):
        waypoint_joints(path, ("a", "b"), 0, ("a", "b", "c"))
    path.points[0].positions = [float("nan"), 0]
    with pytest.raises(ValueError, match="finite waypoint"):
        waypoint_joints(path, ("a", "b"), 0, ("a", "b"))
