# Cellpose-SAM instance segmentation

**Custom → ML → Segmentation** contains **Cellpose-SAM instance segmentation**
(`ml.cellpose_segment`). Connect a 2D microscopy image. The block emits an
integer label map, foreground mask, instance count, and execution report.
Use **Measure label regions** (`inspect.measure_label_regions`) or the
example's measurement branch to inspect individual instances.

## Runtime and weights

Cellpose installs a headless OpenCV wheel. Use a separate environment so the
app and Cellpose each load their own OpenCV installation. From the checkout
root on Windows, run the following setup.

```powershell
py -3.14 -m venv .local/runtimes/cellpose-cpu
$cellposePython = ".\.local\runtimes\cellpose-cpu\Scripts\python.exe"
& $cellposePython -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.0" torchvision
& $cellposePython -m pip install "cellpose==4.2.1.1"
```

For an installation elsewhere, set `OPENCV_DATAFLOW_CELLPOSE_PYTHON` to
the absolute path of the separate interpreter before starting the app. The
checkout's `.venv` uses the sibling `.local` runtime above by default.

Select a local Cellpose-SAM ViT-L checkpoint and set its **Model sha256**.
Each activation uses a bounded worker, verifies a temporary copy of the
checkpoint, then loads it in PyTorch's weights-only mode. Keep temporary
space for the copy. The example uses a 1.23 GB checkpoint. Its README
includes the exact model release and SHA-256. The worker performs inference
offline. [Supported models and their settings](https://cellpose.readthedocs.io/en/latest/models.html)

## Wire and check the tool

1. Use **Channel** to keep the supplied grayscale or RGB image, convert
   to grayscale, or select a named color channel. Input depths are uint8,
   uint16, and float32.
2. Use percentile normalization for raw microscopy values or supply samples
   in [0, 1]. **Diameter** sets a typical instance size in pixels. Zero keeps
   the source scale. **Flow threshold** controls shape consistency, and
   **Cell score threshold** controls the native foreground cutoff.
3. Use **Minimum size** and **Maximum size fraction** to remove small or large
   instances. A **Mask** or **Region** filters by fractional overlap after
   inference. A retained instance keeps its whole area and original label ID.
4. Read **Labels** as source-grid int32 values with zero as background.
   **Mask** is the union of retained instances. **Count** counts distinct
   positive IDs. **Report** gives the checkpoint hash, runtime version,
   actual device, settings, and counts before and after selection.
5. Enable **Emit diagnostics** to view the native flow-color image and raw
   foreground scores. The diagnostics describe the inference before selection.
   They use the same pixel grid as **Labels**.

The [BBBC039 example](<../examples/custom tools/cellpose_nuclei/README.md>)
connects the result and a manual label map to separate measurement blocks.
2D CPU inference is qualified. GPU execution, other backbones, and calibrated
3D stacks are future roadmap work.
