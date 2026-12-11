"""Owned worker and bounded local transport for medical registration."""

import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .managed_process import ManagedProcess
from .parameter_validation import ValidationError
from .payloads import ValuePacket
from .run_profiles import captures, profile
from .simpleitk_affine import medical_affine
from .simpleitk_alignment import aligned_medical_input
from .simpleitk_image import (
    META_MODEL,
    MedicalImage,
    check_allocation,
    geometry,
    pixel_types,
    set_information,
    sitk_module,
)

_PROTOCOL = "simpleitk_registration_worker_v1"
_MAX_JSON_BYTES = 64 * 1024
_MAX_REPORT_BYTES = 256 * 1024
_MAX_PROGRESS_LINE = 8192
_MAX_PROGRESS_BYTES = 16 * 1024 * 1024
_PROGRESS_PHASES = ("level_started", "iteration", "level_finished", "resampling", "displacement")
_IMAGE_PORTS = ("fixed", "moving", "fixed_mask", "moving_mask")
_ENTRY = """import sys
sys.path.insert(0, sys.argv[1])
from opencv_dataflow.simpleitk_registration_worker import worker_main
raise SystemExit(worker_main())
"""


def _worker_command():
    package_parent = Path(__file__).resolve().parent.parent
    return [sys.executable, "-I", "-u", "-c", _ENTRY, str(package_parent)]


def _write_json(path, data, maximum=_MAX_JSON_BYTES):
    encoded = json.dumps(data, allow_nan=False).encode("utf-8")
    if len(encoded) > maximum:
        raise ValidationError("Medical registration worker JSON exceeds its byte limit")
    path.write_bytes(encoded)


def _read_json(path, maximum=_MAX_JSON_BYTES):
    with path.open("rb") as stream:
        raw = stream.read(maximum + 1)
    if len(raw) > maximum:
        raise ValidationError("Medical registration worker JSON exceeds its byte limit")
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("protocol") != _PROTOCOL:
        raise ValidationError("Invalid medical registration worker document")
    json.dumps(data, allow_nan=False)
    return data


def _read_pixels(path, size_xyz, dtypes, *, components=1):
    expected_shape = tuple(reversed(size_xyz))
    if components > 1:
        expected_shape += (components,)
    with path.open("rb") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValidationError("Unsupported medical registration worker array format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != expected_shape or fortran or dtype not in dtypes:
            raise ValidationError(
                "Medical registration worker array differs from its expected grid"
            )
        check_allocation(size_xyz, components, dtype.itemsize)
        count = math.prod(shape)
        if os.fstat(stream.fileno()).st_size - stream.tell() != count * dtype.itemsize:
            raise ValidationError("Medical registration worker array has an invalid byte count")
        return np.fromfile(stream, dtype=dtype, count=count).reshape(shape)


def _ticket_payload(block, port):
    ticket = block.input_payloads.get(port, {}).get("ticket")
    return {"ticket": ticket} if ticket is not None else {}


def _stage_request(work, block, inputs, fixed, moving, check_stop):
    sitk = sitk_module()
    images = {"fixed": fixed, "moving": moving}
    for side, reference in tuple(images.items()):
        port = f"{side}_mask"
        if port in inputs:
            images[port] = aligned_medical_input(
                block, reference, inputs, port, reference_name=side
            )
    describe = {}
    for port, image in images.items():
        check_stop()
        if image.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Use a scalar medical image", port)
        pixels = sitk.GetArrayViewFromImage(image)
        np.save(work / f"{port}.npy", pixels, allow_pickle=False)
        describe[port] = {**geometry(image), "dtype": pixels.dtype.str}
    request = {
        "protocol": _PROTOCOL,
        "block_type": block.type_id,
        "parameters": {name: block.parameters[name] for name in block.defaults},
        "images": describe,
        "payloads": {port: _ticket_payload(block, port) for port in images},
        "progress": captures(block, "registration_progress"),
    }
    if "initial_transform" in inputs:
        matrix = medical_affine(inputs["initial_transform"], "initial_transform")
        request["initial_transform"] = matrix.tolist() if matrix is not None else []
        request["payloads"]["initial_transform"] = _ticket_payload(block, "initial_transform")
    _write_json(work / "request.json", request)


def _progress_reader(path, report_event, check_stop):
    offset = 0

    def drain():
        nonlocal offset
        if not path.exists():
            return
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > _MAX_PROGRESS_BYTES:
                raise ValidationError("Medical registration worker progress exceeds its byte limit")
            stream.seek(offset)
            while data := stream.readline(_MAX_PROGRESS_LINE + 1):
                check_stop()
                if len(data) > _MAX_PROGRESS_LINE:
                    raise ValidationError(
                        "Medical registration worker progress exceeds its byte limit"
                    )
                if not data.endswith(b"\n"):
                    return
                event = json.loads(data)
                if not isinstance(event, dict) or event.get("phase") not in _PROGRESS_PHASES:
                    raise ValidationError("Invalid medical registration worker progress")
                report_event("registration_progress", event)
                offset = stream.tell()

    return drain


def run_isolated(block, inputs, fixed, moving):
    timeout = float(block.parameters["worker_timeout_seconds"])
    deadline = monotonic() + timeout
    message = f"Medical registration worker exceeded its {timeout:g} second time limit"

    def check_stop():
        if block._cancelled():
            raise InterruptedError("Medical registration worker cancelled")
        if monotonic() >= deadline:
            raise TimeoutError(message)

    with TemporaryDirectory(prefix="dataflow-medical-registration-") as directory:
        work = Path(directory)
        _stage_request(work, block, inputs, fixed, moving, check_stop)
        check_stop()
        capture_progress = captures(block, "registration_progress")
        drain = _progress_reader(work / "progress.jsonl", block.report_event, check_stop)

        def poll():
            if block._cancelled():
                return True
            if capture_progress:
                drain()
            return block._cancelled()

        worker = ManagedProcess(
            _worker_command(),
            work,
            os.environ.copy(),
            memory_limit=int(block.parameters["worker_memory_mib"]) * 1024 * 1024,
        )
        try:
            status = worker.wait(max(0.0, deadline - monotonic()), poll)
            check_stop()
            if capture_progress:
                drain()
            check_stop()
            tail = worker.tail()
        except TimeoutError as exc:
            raise TimeoutError(message) from exc
        finally:
            worker.close(timeout=0.0)

        report_path = work / "report.json"
        if not report_path.is_file():
            raise RuntimeError(
                f"Medical registration worker exited with code {status}. {tail[-512:]}"
            )
        report = _read_json(report_path, _MAX_REPORT_BYTES)
        error = report.get("message", "Medical registration worker returned an invalid result")
        if status or report.get("status") != "success":
            if report.get("status") == "invalid":
                raise ValidationError(error)
            raise RuntimeError(error)
        deformable = block.type_id == "sitk.register_bspline"
        if report.get("result_kind") != ("displacement" if deformable else "matrix"):
            raise ValidationError("Medical registration worker returned the wrong transform kind")
        info = report.get("info")
        if (
            not isinstance(info, dict)
            or info.get("fixed_grid") != geometry(fixed)
            or info.get("moving_grid") != geometry(moving)
            or info.get("transform_direction") != "fixed_to_moving"
            or type(info.get("iterations")) is not int
            or info["iterations"] < 0
            or type(info.get("metric_valid_points")) is not int
            or info["metric_valid_points"] <= 0
        ):
            raise ValidationError("Medical registration worker returned invalid fit diagnostics")
        check_stop()
        size = list(fixed.GetSize())
        pixels = _read_pixels(
            work / "aligned.npy", size, (np.dtype("float32"), np.dtype("float64"))
        )
        if not math.isfinite(pixels.min()) or not math.isfinite(pixels.max()):
            raise ValidationError("Medical registration worker returned nonfinite intensities")
        output = sitk_module().GetImageFromArray(pixels)
        output.CopyInformation(fixed)
        check_stop()
        info.update(
            execution_mode="isolated", worker_threads=int(block.parameters["worker_threads"])
        )
        if deformable:
            vectors = _read_pixels(
                work / "displacement.npy",
                size,
                (np.dtype("float64"),),
                components=fixed.GetDimension(),
            )
            if not math.isfinite(vectors.min()) or not math.isfinite(vectors.max()):
                raise ValidationError(
                    "Medical registration worker returned nonfinite displacements"
                )
            field = sitk_module().GetImageFromArray(vectors, isVector=True)
            field.CopyInformation(fixed)
            check_stop()
            return block._displacement_result(output, field, info, report.get("spline"))
        matrix = medical_affine(report.get("transform"), "transform")
        if matrix is None or matrix.shape != (fixed.GetDimension() + 1,) * 2:
            raise ValidationError("Medical registration worker returned an invalid transform")
        return block._aligned_result(output, matrix, matrix[:-1, -1].tolist(), info)


class _ProgressRelay:
    """Forward only bounded registration progress from the isolated block."""

    def __init__(self, stream):
        self.stream = stream

    def emit(self, event):
        if event["kind"] == "registration_progress":
            self.stream.write(json.dumps(event["data"], allow_nan=False).encode("utf-8") + b"\n")


def worker_main():
    from .simpleitk_deformable import MedicalBSplineRegistration
    from .simpleitk_registration import (
        MedicalAffineRegistration,
        MedicalRigidRegistration,
        MedicalSimilarityRegistration,
        MedicalTranslationRegistration,
    )

    classes = {
        block.type_id: block
        for block in (
            MedicalAffineRegistration,
            MedicalRigidRegistration,
            MedicalSimilarityRegistration,
            MedicalTranslationRegistration,
            MedicalBSplineRegistration,
        )
    }
    work = Path.cwd()
    request = _read_json(work / "request.json")
    parameters = {**request["parameters"], "execution_mode": "in_process"}
    block = classes[request["block_type"]](parameters=parameters)
    block.run_profile = profile("balanced" if request["progress"] else "lean")
    block.validate_parameters()
    sitk = sitk_module()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(parameters["worker_threads"]))
    supported = pixel_types().values()
    inputs = {}
    for port in _IMAGE_PORTS:
        if port not in request["images"]:
            continue
        desc = request["images"][port]
        dtype = np.dtype(desc["dtype"])
        if dtype not in supported:
            raise ValidationError("Invalid medical registration worker image dtype")
        pixels = _read_pixels(work / f"{port}.npy", desc["size_xyz"], (dtype,))
        native = sitk.GetImageFromArray(pixels)
        set_information(native, {"model": META_MODEL, **desc})
        inputs[port] = ValuePacket(MedicalImage(native), request["payloads"][port])
    if "initial_transform" in request:
        inputs["initial_transform"] = ValuePacket(
            request["initial_transform"], request["payloads"]["initial_transform"]
        )
    with (work / "progress.jsonl").open("wb", buffering=0) as stream:
        block._activity = _ProgressRelay(stream)
        result = block.execute(inputs)
    report = {"protocol": _PROTOCOL}
    if result is None or not result.passed:
        status = "invalid" if block.error_kind == "invalid" else "error"
        error = (
            (block.error.partition(": ")[2] or block.error) if result is None else result.message
        )
        report.update(status=status, message=error[:2048])
        _write_json(work / "report.json", report)
        return 2
    output = result.outputs["image"].image
    np.save(work / "aligned.npy", sitk.GetArrayViewFromImage(output), allow_pickle=False)
    report.update(status="success", info=result.outputs["info"])
    if "displacement" in result.outputs:
        field = result.outputs["displacement"].image
        np.save(work / "displacement.npy", sitk.GetArrayViewFromImage(field), allow_pickle=False)
        report["result_kind"] = "displacement"
        report["spline"] = result.outputs["transform_record"]["spline"]
    else:
        report.update(result_kind="matrix", transform=result.outputs["transform"])
    _write_json(work / "report.json", report, _MAX_REPORT_BYTES)
    return 0
