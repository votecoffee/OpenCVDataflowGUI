"""Exercise the native calibration exporter, explicit units, and the real replay."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.opencv_calibration_file import LoadOpenCVCalibration, SaveOpenCVCalibration
from opencv_dataflow.payloads import NO_VALUE

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "OpenCV Python Samples"


def profile_inputs():
    profile = {
        "model": "opencv_pinhole_v1", "camera_matrix": [[530, 0, 320], [0, 520, 240], [0, 0, 1]],
        "distortion": [-0.16, 0.06, 0, 0.002, 0], "image_size": [640, 480], "rms_pixels": 0.2,
        "units": "mm", "views": 1,
    }
    report = {
        "model": "pinhole_fit_report_v1", "rms_pixels": 0.2, "translation_units": "mm",
        "pose_direction": "board_to_camera", "views": [
            {
                "view_index": 0, "rms_pixels": 0.2, "rotation_vector_radians": [0.2, 0.1, 0],
                "translation_vector": [2, 8, 500],
            },
        ],
    }
    board = {
        "board_size": [2, 2], "square_size": 10, "grid_points": [
            [0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0],
        ],
    }
    return {"calibration": profile, "fit_report": report, "board": board}


@pytest.mark.parametrize("encoding", ["yaml", "xml", "json"])
def test_memory_roundtrip_and_independent_native_reader(encoding):
    known = profile_inputs()
    saver = SaveOpenCVCalibration(parameters={"format": encoding})
    result = saver.execute(known)
    assert result is not None, saver.error
    saved = result.outputs
    raw = cv2.FileStorage(saved["storage"], cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    try:
        assert raw.getNode("dataflow_target_units").string() == "mm"
        np.testing.assert_array_equal(raw.getNode("camera_matrix").mat(),
                                      known["calibration"]["camera_matrix"])
        np.testing.assert_array_equal(raw.getNode("extrinsic_parameters").mat(),
                                      [[0.2, 0.1, 0, 2, 8, 500]])
        np.testing.assert_array_equal(raw.getNode("per_view_reprojection_errors").mat(), [[0.2]])
    finally:
        raw.release()
    block = LoadOpenCVCalibration(parameters={"source": "storage", "units": "from_file"})
    restored = block.execute({"storage": saved["storage"]}).outputs
    clean = dict(restored["calibration"])
    assert clean.pop("source_file_sha256") == saved["info"]["sha256"]
    assert clean == known["calibration"]
    assert restored["fit_report"]["views"][0]["translation_vector"] == [2, 8, 500]
    for key, value in known["board"].items():
        assert restored["info"][key] == value


def test_disk_export_uses_suffix_and_preserves_existing_file(tmp_path):
    path = tmp_path / "fitted.yml"
    saver = SaveOpenCVCalibration(parameters={"format": "json", "path": path.name})
    saver.project_dir = tmp_path
    profile = profile_inputs()["calibration"]
    saved = saver.execute({"calibration": profile})
    encoded = path.read_bytes()
    assert encoded.startswith(b"%YAML")
    assert encoded == saved.outputs["storage"].encode("utf-8")
    assert saver.execute({"calibration": profile}) is None
    assert path.read_bytes() == encoded
    loader = LoadOpenCVCalibration(parameters={"path": path.name, "units": "from_file"})
    loader.project_dir = tmp_path
    restored = loader.execute({}).outputs
    assert restored["fit_report"] is NO_VALUE
    assert restored["calibration"]["views"] == 0


def test_inconsistent_fitted_metadata_has_no_storage_output():
    known = profile_inputs()
    known["fit_report"]["translation_units"] = "m"
    saver = SaveOpenCVCalibration()
    assert saver.execute(known) is None
    assert "same calibration" in saver.error and not saver.current_emissions
    loader = LoadOpenCVCalibration(parameters={"source": "storage", "units": "from_file"})
    old = (EXAMPLE / "mono_calibration_file/assets/checkerboard.yml").read_text(encoding="utf-8")
    assert loader.execute({"storage": old}) is None
    assert "target units" in loader.error and not loader.current_emissions


@pytest.mark.local_examples
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_measured_roundtrip_matches_the_direct_undistortion(profile):
    path = EXAMPLE / "calibration_storage_roundtrip/project.json"
    graph = Graph.load(path, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        results = graph.blocks
        active = ("source", "encode", "restored", "difference")
        assert all(results[key].state == "pass" for key in active)
        original = results["photo"].last_result.outputs["image"]
        corrected = results["roundtrip"].last_result.outputs["image"]
        assert np.any(original != corrected)
        assert results["difference"].last_result.outputs["value"] == 0.0
        a, b = (results[key].last_result.outputs for key in ("source", "restored"))
        assert a["info"]["view_count"] == b["info"]["view_count"] == 10
        assert a["fit_report"]["views"] == b["fit_report"]["views"]
    finally:
        graph.close()
