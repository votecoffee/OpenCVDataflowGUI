import pytest

from opencv_dataflow_pick_backend.worker import PregraspRejection, operation_error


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
