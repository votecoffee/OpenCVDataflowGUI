# InsightFace face detection

**Custom → ML → Face detection** contains **Detect faces and landmarks
(InsightFace)**, block ID `ml.insightface_detect`. Connect an image and,
if needed, a **Mask** or **Region** to keep detections with selected centers.
The block uses ONNX Runtime CPU for local SCRFD models.

## Runtime setup

InsightFace installs its own OpenCV wheel. Give it a separate environment to
keep both versions usable. From the repository root on Windows, run:

```powershell
py -3.14 -m venv .local/runtimes/insightface-cpu
.\.local\runtimes\insightface-cpu\Scripts\python.exe -m pip install insightface==2.1
```

The app's repository `.venv` looks for that sibling runtime. For a different
installation or operating system, set `OPENCV_DATAFLOW_INSIGHTFACE_PYTHON` to
the absolute path of the separate interpreter before starting the app. The
selected interpreter is host configuration. Each execution starts an isolated
worker with a configurable timeout.

## Wiring and results

1. Set **Model path** to a trusted local SCRFD ONNX file and **Model sha256**
   to the file's SHA-256. In PowerShell, use `Get-FileHash -Algorithm SHA256`.
   Compatible exports have a float32 NCHW input and six, nine, ten, or fifteen
   ordered SCRFD outputs. Use a model whose license covers the intended use.
2. Set confidence, NMS, and minimum face count. For dynamic models, choose
   network axes between 128 and 1024. Axes must be multiples of 32 for
   three-level heads or 128 for five-level heads. Fixed axes come from the model.
3. Run the graph. **Image** preserves the original pixels. **Collection**
   contains confidence-ordered detection boxes with optional five named
   landmarks under each item's geometry. **Count** is the retained count.
   A run fails the judgment when fewer than **Minimum faces** remain.
4. Inspect **Report** for the weight hash, actual CPU execution provider,
   input geometry, and preprocessing revision. Result graphics show the
   retained boxes and in-frame landmarks on the original image.

Inference uses aspect-preserving resize and right/bottom padding. Box centers
in padding are discarded. Box edges and landmark pixel centers map back with
the measured horizontal and vertical resize scales. The worker transfers at
most 512 native post-NMS candidates to the block before selection.

The block reads only the selected hash-pinned model and has no download path.
InsightFace's library code uses MIT terms. Its upstream pretrained models have
noncommercial research terms. [Upstream model terms](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)

The [runnable geometry example](<../examples/custom tools/insightface_scrfd/README.md>)
uses a repository-authored ONNX fixture with prescribed outputs to check execution,
coordinate mapping, and drawing. Face alignment and pairwise comparison remain
roadmap items. [Optional backend roadmap](optional-vision-backends-roadmap.md#vb-05--insightface)
