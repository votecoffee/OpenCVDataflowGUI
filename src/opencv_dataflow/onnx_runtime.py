"""Standalone ONNX Runtime sessions for the app's portable tensor interface."""

from time import perf_counter_ns

import numpy as np

from .parameter_validation import ValidationError

ORT_CPU = "onnxruntime_cpu"
CPU_PROVIDER = "CPUExecutionProvider"


def load_runtime_snapshot(raw, threads):
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            'Install the ONNX Runtime CPU extra with python -m pip install ".[onnxruntime]"'
        ) from exc
    if CPU_PROVIDER not in ort.get_available_providers():
        raise ValidationError("ONNX Runtime CPU provider is unavailable", "runtime")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    started = perf_counter_ns()
    session = ort.InferenceSession(raw, sess_options=options, providers=[CPU_PROVIDER])
    startup_ms = (perf_counter_ns() - started) / 1e6
    session.disable_fallback()
    if session.get_providers() != [CPU_PROVIDER]:
        raise ValidationError("ONNX Runtime did not select the requested CPU provider", "runtime")
    return (
        session,
        {
            "model": "onnx_import_v1",
            "transport": "memory_buffer",
            "runtime": ORT_CPU,
            "runtime_version": ort.__version__,
            "snapshot_bytes": len(raw),
            "temporary_file_retained": False,
            "providers": session.get_providers(),
        },
        startup_ms,
    )


def bind_runtime_inputs(session, inputs):
    model_inputs = {arg.name: arg for arg in session.get_inputs()}
    if len(inputs) == 1 and not inputs[0][0] and len(model_inputs) == 1:
        inputs = ((next(iter(model_inputs)), inputs[0][1]),)
    supplied = {name for name, _ in inputs}
    if supplied != model_inputs.keys() or len(supplied) != len(inputs):
        raise ValidationError(
            f"Use exact ONNX input names. Missing {sorted(model_inputs.keys() - supplied)}, "
            f"unexpected {sorted(supplied - model_inputs.keys())}"
        )
    for name, value in inputs:
        arg = model_inputs[name]
        if arg.type != "tensor(float)" or value.dtype != np.float32:
            raise ValidationError(f"ONNX input {name!r} must accept a float32 tensor")
        if len(arg.shape) != value.ndim or any(
            isinstance(declared, int) and declared != actual
            for declared, actual in zip(arg.shape, value.shape)
        ):
            raise ValidationError(
                f"ONNX input {name!r} expects shape {arg.shape}, got {list(value.shape)}"
            )
    return inputs
