"""Run one SCRFD inference in an explicitly configured InsightFace environment."""

import json
from pathlib import Path


def main():
    import cv2
    import insightface
    import numpy as np
    import onnxruntime as ort
    from insightface.model_zoo.scrfd import SCRFD

    p = json.loads(Path("request.json").read_text("utf-8"))
    image = np.load("input.npy", allow_pickle=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = p["threads"]
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        Path("model.onnx").read_bytes(), sess_options=options, providers=["CPUExecutionProvider"]
    )
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise ValueError(f"Expected ONNX Runtime CPU, received {providers}")
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (
        len(inputs) != 1
        or inputs[0].type != "tensor(float)"
        or len(inputs[0].shape) != 4
        or inputs[0].shape[:2] != [1, 3]
        or len(outputs) not in (6, 9, 10, 15)
    ):
        raise ValueError("Expected a float32 SCRFD NCHW input and ordered SCRFD output heads")
    model_h, model_w = inputs[0].shape[2:]
    width = model_w if isinstance(model_w, int) else p["input_width"]
    height = model_h if isinstance(model_h, int) else p["input_height"]
    stride = 128 if len(outputs) in (10, 15) else 32
    if any(axis < 128 or axis > 1024 or axis % stride for axis in (width, height)):
        raise ValueError(f"SCRFD input axes must be 128..1024 and divisible by {stride}")

    source_h, source_w = image.shape[:2]
    scale = min(width / source_w, height / source_h)
    resized_w = max(1, round(source_w * scale))
    resized_h = max(1, round(source_h * scale))
    canvas = np.zeros((height, width, 3), np.uint8)
    canvas[:resized_h, :resized_w] = cv2.resize(image, (resized_w, resized_h))

    detector = SCRFD(session=session, static_shape_sessions=False)
    detector.prepare(ctx_id=0, nms_thresh=p["nms_threshold"], input_size=(width, height))
    boxes, landmarks = detector.detect(
        canvas, input_size=(width, height), det_thresh=p["minimum_confidence"]
    )
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 5
        or not np.isfinite(boxes).all()
        or np.any((boxes[:, 4] < 0) | (boxes[:, 4] > 1))
        or (
            landmarks is not None
            and (landmarks.shape != (len(boxes), 5, 2) or not np.isfinite(landmarks).all())
        )
    ):
        raise ValueError("SCRFD returned invalid bounding boxes, scores or landmarks")
    limit = 512
    report = {
        "boxes": boxes[:limit].tolist(),
        "landmarks": landmarks[:limit].tolist() if landmarks is not None else None,
        "native_count": len(boxes),
        "network_size": [width, height],
        "resized_size": [resized_w, resized_h],
        "providers": providers,
        "onnxruntime_version": ort.__version__,
        "insightface_version": insightface.__version__,
    }
    Path("response.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
