# Standalone ONNX Runtime CPU

From the repository root, install the optional backend in the application's
Python environment.

```powershell
python -m pip install ".[onnxruntime]"
```

| Toolbox block | Type ID | Input |
| --- | --- | --- |
| DNN ONNX inference | `ml.dnn` | A single image and optional region or mask |
| Multi-input ONNX inference | `ml.dnn_multi` | One to four named image or numeric tensors |
| Batched ONNX image inference | `ml.dnn_batch` | An ordered image group with optional aligned masks or regions |

Set **Runtime** to `onnxruntime_cpu`, select a self-contained ONNX model, and
set **Ort threads** to the desired intra-op thread limit (1–32, default 1).
The session runs operators sequentially, with CPU as its sole execution
provider. Independent blocks remain subject to the graph's scheduling rules.
OpenCV DNN remains the default. Its separate **Engine → ort** option uses the
OpenCV-integrated importer and still depends on the OpenCV build.

1. Match the model's float32 input shapes and channel order. For a single-image
   model with exactly one input, a blank **Input name** uses that input. Supply
   exact input names for multi-input and batched inference.
2. Leave **Output names** empty to return all model outputs, or give a JSON
   list of exact names in the desired order. The block retains dense real
   numeric arrays as float32 tensor records. Raw int8/uint8 output models
   need explicit dequantization in the model. The element limit applies to
   retained outputs after native execution.
3. Run and inspect **Results → Receipt**. Use **Summary** for artifact identity,
   provider, runtime version, thread settings and shapes. **Detailed** adds
   hashes of input and output tensors. A cold call records session creation
   time and forward wall time. A warm call records reuse and forward wall time.
   These figures exclude application preprocessing and output conversion.

Open the [CPU comparison examples](<../examples/Optional packages/ONNX Runtime/README.md>)
for the same image on both runtimes, named inputs, and a two-image batch with
a one-image tail that reuses the same session. For headless runs use the
[assistant CLI](assistant-development.md) with a saved project. The Python API exposes
`runtime` and `ort_threads` in the same parameter map as other DNN settings.

The loader imports the model from an immutable snapshot (up to 256 MiB).
External ONNX weights need to be embedded first. For repeatable deployment,
[seal a model contract](model-contracts.md) to pin the bytes, active
preprocessing settings, and CPU runtime selection. Changing the runtime or
thread limit requires exporting a new contract. The runtime verifies the
session provider. A missing dependency, model binding error or failed execution
produces a block diagnostic and no new tensor output.

The profiling variants also accept the CPU runtime. **Optional** retains the
output and reports forward wall time with layer profiling unavailable.
**Required** returns a validation error when layer timing is unavailable.
GPU providers and per-node timing and placement evidence remain roadmap items.

[ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)
· [ONNX Runtime thread settings](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
