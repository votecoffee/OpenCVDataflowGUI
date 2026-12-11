"""Native calibration import preserves matrices, units, and board-to-camera poses."""

import hashlib

import cv2
import numpy as np
import pytest

from opencv_dataflow.calibration_pose_scene import CalibrationPoseScene
from opencv_dataflow.opencv_calibration_file import LoadOpenCVCalibration
from opencv_dataflow.payloads import NO_VALUE


_MATRIX = np.array([[520.0, 0, 312.0], [0, 497.0, 233.0], [0, 0, 1.0]])
_POSES = np.array([[0.1, 0, 0, -20, 45, 480], [0, -0.25, 0, 35, -20, 535]])
_GRID = np.array([[0, 0, 0], [25, 0, 0], [0, 25, 0], [25, 25, 0]], dtype=np.float32)


def _write(path, *, grid="matrix", intrinsics_only=False, **changes):
    values = {
        "image_width": 640, "image_height": 480, "board_width": 2, "board_height": 2,
        "square_size": 25.0, "camera_matrix": _MATRIX,
        "distortion_coefficients": np.array([[-0.11, 0.03, 0.001, 0.0, 0.002]]),
        "avg_reprojection_error": 0.16,
    }
    if not intrinsics_only:
        values.update(
            extrinsic_parameters=_POSES, nframes=2,
            per_view_reprojection_errors=np.array([[0.14], [0.18]], dtype=np.float32),
        )
    values.update(changes)
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    assert storage.isOpened()
    try:
        for name, data in values.items():
            storage.write(name, data)
        if grid == "flat":
            storage.startWriteStruct("grid_points", cv2.FileNode_SEQ)
            for coordinate in _GRID.flat:
                storage.write("", float(coordinate))
            storage.endWriteStruct()
        else:
            points = _GRID.reshape(-1, 1, 3) if grid == "interleaved" else _GRID
            storage.write("grid_points", points)
    finally:
        storage.release()


def _load(path):
    block = LoadOpenCVCalibration(parameters={"path": path.name, "units": "mm"})
    block.project_dir = path.parent
    return block, block.execute({})


@pytest.mark.parametrize(("extension", "grid"), [
    (".yml", "flat"), (".xml", "matrix"), (".json", "interleaved"),
])
def test_native_file_drives_the_scene(tmp_path, extension, grid):
    path = tmp_path / f"calibration{extension}"
    _write(path, grid=grid)
    block, result = _load(path)
    assert result and result.passed, block.error
    calibration, report, info = (result.outputs[key] for key in ("calibration", "fit_report", "info"))
    assert calibration["views"] == report["worst_view_index"] + 1 == info["view_count"] == 2
    assert calibration["image_size"] == [640, 480] and calibration["units"] == "mm"
    np.testing.assert_array_equal(calibration["camera_matrix"], _MATRIX)
    np.testing.assert_array_equal(info["grid_points"], _GRID)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert calibration["source_file_sha256"] == report["source_file_sha256"] == info["sha256"] == digest
    assert report["views"][1]["rotation_vector_radians"] == _POSES[1, :3].tolist()

    scene = CalibrationPoseScene(parameters={"view_number": 2, "reference": "board"})
    result = scene.execute({"calibration": calibration, "fit_report": report})
    (view,) = result.outputs["report"]["views"]
    rotation, _ = cv2.Rodrigues(_POSES[1, :3])
    np.testing.assert_allclose(np.array(view["pose"])[:3, 3], -rotation.T @ _POSES[1, 3:])
    other = {**report, "source_file_sha256": "0" * 64}
    assert scene.execute({"calibration": calibration, "fit_report": other}) is None
    assert "same calibration file" in scene.error


def test_intrinsics_only_omit_fit_report(tmp_path):
    path = tmp_path / "intrinsics.yml"
    _write(path, intrinsics_only=True)
    block, result = _load(path)
    assert result and result.outputs["fit_report"] is NO_VALUE
    assert result.outputs["calibration"]["views"] == 0
    assert not block.current_emissions.get("fit_report")


@pytest.mark.parametrize(("changes", "error"), [
    ({"camera_matrix": np.eye(4)}, "camera_matrix"),
    ({"nframes": 3}, "nframes"),
    ({"per_view_reprojection_errors": np.array([[-0.1], [0.2]])}, "nonnegative RMS"),
    ({"extrinsic_parameters": np.zeros((65, 6))}, "dimensions"),
    ({"distortion_coefficients": np.zeros((2, 2))}, "row or column"),
])
def test_rejects_invalid_native_values(tmp_path, changes, error):
    path = tmp_path / "invalid.yml"
    _write(path, **changes)
    block, result = _load(path)
    assert result is None and error in block.error
    assert not block.current_emissions


def test_rejects_malformed_and_oversized_file(tmp_path):
    path = tmp_path / "invalid.yml"
    path.write_bytes(b"invalid YAML")
    block, result = _load(path)
    assert result is None and "OpenCV FileStorage" in block.error
    path.write_bytes(b"x" * (2 * 1024 * 1024 + 1))
    block, result = _load(path)
    assert result is None and "2 MiB" in block.error
