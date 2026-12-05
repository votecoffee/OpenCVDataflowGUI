# ONNX Runtime CPU inference

Install the [ONNX Runtime CPU extra](../../../docs/onnxruntime-cpu.md), open a
project, and press **Run**. In **Results → Receipt**, look for
`CPUExecutionProvider` and the session creation and forward times. Press
**Run** again to see reuse on the next activation.

| Project | What to inspect |
| --- | --- |
| [single.json](single.json) | Compare the same image's RGB means and squared means across ONNX Runtime CPU and OpenCV DNN. Red is dominant. |
| [multi.json](multi.json) | Inspect the two named inputs and the RGB-minus-grayscale output. Red has the largest difference. |
| [batch.json](batch.json) | Inspect two native calls with 2 and 1 rows respectively. The tail reuses the session. Three source tickets survive, and the selected second result is green. |

```powershell
opencv-dataflow-api run "examples/Optional packages/ONNX Runtime/batch.json" --summary
```

The images and arithmetic models are original MIT fixtures reused from the
[model contract examples](<../../opencv tools/model_contracts/README.md>).
`build_example.py` regenerates these projects and copies the small local
fixtures. No model download is required.
