"""Run a pinned Cellpose-SAM checkpoint in a separate CPU Python environment."""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

MAX_WEIGHTS = 2 * 1024**3
CELLPOSE_VERSION = "4.2.1.1"


def snapshot(source, target, expected):
    digest, size = hashlib.sha256(), 0
    with source.open("rb") as incoming, target.open("xb") as output:
        while chunk := incoming.read(4 * 1024**2):
            size += len(chunk)
            if size > MAX_WEIGHTS:
                raise ValueError("Cellpose weights exceed 2 GiB")
            digest.update(chunk)
            output.write(chunk)
    if not size or digest.hexdigest() != expected:
        raise ValueError("Cellpose checkpoint SHA-256 differs")
    return {"bytes": size, "sha256": expected}


def main():
    p = json.loads(Path("request.json").read_text("utf-8"))
    checkpoint = Path("checkpoint").resolve()
    identity = snapshot(Path(p["model_path"]), checkpoint, p["model_sha256"])
    if version("cellpose") != CELLPOSE_VERSION:
        raise ValueError(f"Use Cellpose {CELLPOSE_VERSION} in the isolated runtime")
    os.environ.update(
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        CELLPOSE_LOCAL_MODELS_PATH=str(Path("local-models").resolve()),
    )
    import numpy as np
    import torch
    from cellpose import models

    torch.set_num_threads(p["threads"])
    torch.set_num_interop_threads(1)
    if models.get_backbone(str(checkpoint)) != "sam_vitl":
        raise ValueError("Use a Cellpose-SAM checkpoint with the ViT-L backbone")
    device = torch.device("cpu")
    model = models.CellposeModel(
        gpu=False,
        device=device,
        pretrained_model=str(checkpoint),
        use_bfloat16=p["precision"] == "bfloat16",
    )
    if model.device.type != "cpu" or Path(model.pretrained_model).resolve() != checkpoint:
        raise ValueError("Cellpose did not load the pinned checkpoint on CPU")
    image = np.load("image.npy", allow_pickle=False)
    normalization = (
        {"percentile": p["percentiles"], "normalize": True}
        if p["normalization"] == "percentile"
        else False
    )
    with torch.inference_mode():
        labels, flows, _ = model.eval(
            image,
            channel_axis=2 if image.ndim == 3 else None,
            normalize=normalization,
            resample=True,
            do_3D=False,
            diameter=p["diameter"] or None,
            batch_size=p["batch_size"],
            flow_threshold=p["flow_threshold"],
            cellprob_threshold=p["cell_score_threshold"],
            min_size=p["min_size"],
            max_size_fraction=p["max_size_fraction"],
            niter=p["iterations"] or None,
            tile_overlap=p["tile_overlap"],
        )
    labels = np.asarray(labels)
    if (
        labels.shape != image.shape[:2]
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() > labels.size
    ):
        raise ValueError("Cellpose returned an invalid source-grid label map")
    np.save("labels.npy", labels.astype(np.int32), allow_pickle=False)
    if p["emit_diagnostics"]:
        flow, score = np.asarray(flows[0]), np.asarray(flows[2])
        if (
            flow.shape != (*labels.shape, 3)
            or flow.dtype != np.uint8
            or score.shape != labels.shape
            or not np.isfinite(score).all()
        ):
            raise ValueError("Cellpose returned invalid source-grid diagnostics")
        np.save("flow.npy", flow, allow_pickle=False)
        np.save("score.npy", score.astype(np.float32), allow_pickle=False)
    report = {
        "backend": "cellpose",
        "backend_version": CELLPOSE_VERSION,
        "torch": torch.__version__,
        "device": model.device.type,
        "architecture": "sam_vitl",
        "artifact": identity,
    }
    Path("response.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
