"""Rebuild standalone CPU examples from the repository's MIT arithmetic fixtures."""

from contextlib import closing
from pathlib import Path

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "opencv tools/model_contracts"
CASES = {"single": "infer", "multi": "multi", "batch": "infer"}


def copy_asset(source, path):
    raw = source.read_bytes()
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError(f"Preserving different asset at {path}")
    path.write_bytes(raw)


def build():
    registry = builtin_registry()
    (HERE / "assets").mkdir(exist_ok=True)
    for index in range(3):
        path = f"assets/{index}.png"
        copy_asset(SOURCE / path, HERE / path)
    for name in ("single", "multi"):
        copy_asset(SOURCE / f"bundles/{name}/model.onnx", HERE / f"assets/{name}.onnx")
    for name, block_id in CASES.items():
        with closing(Graph.load(SOURCE / f"pinned_{name}.json", registry)) as graph:
            model = graph.blocks[block_id]
            model.parameters.update(
                runtime="onnxruntime_cpu",
                ort_threads=1,
                contract_path="",
                model_path=f"assets/{'single' if name == 'batch' else name}.onnx",
            )
            model.name = "ONNX Runtime CPU"
            note = graph.blocks["attribution"]
            note.name = "ONNX Runtime CPU comparison"
            note.description = (
                "Original MIT arithmetic models and sample images by OpenCVDataflowGUI "
                "contributors. Select the inference block and inspect Results, then Receipt. "
                "The selected CPU provider and model hash are shown for each call. Run "
                "again to see cache reuse. Batch runs two images then one in the same session."
            )
            if name == "single":
                model.parameters["input_name"] = ""
                model.parameters["output_names"] = ["squares", "scores"]
                native = graph.add(
                    registry.create(
                        "ml.dnn",
                        block_id="opencv",
                        parameters={**model.parameters, "runtime": "opencv", "engine": "new"},
                    )
                )
                native.name = "OpenCV DNN comparison"
                native.position = [400, 320]
                native.exposed_outputs.append("receipt")
                graph.connect("source", "image", native.id, "image")
            if name == "multi":
                model.parameters["output_names"] = ["left_mean", "scores"]
            graph.project_dir = HERE
            for block in graph.blocks.values():
                block.project_dir = HERE
            graph.save(HERE / f"{name}.json")


if __name__ == "__main__":
    build()
