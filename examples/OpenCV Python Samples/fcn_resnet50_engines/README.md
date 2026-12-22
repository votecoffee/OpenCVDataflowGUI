# Compare FCN-ResNet50 segmentation across OpenCV engines

Open [project.json](project.json) and run once. It loads a real NASA photograph
and the saved semantic class maps from both CPU runs. **Compare the two engine
outputs** reports per-class IoU and a pixel disagreement mask. The filmstrip
shows the part of the photo selected by class 15, **person**. Double-click it
to inspect the cutout.

The two OpenCV 5.0.0 runs assigned identical classes to all **262,144** source
pixels. Each selected **108,640** person pixels. The report shows mean IoU
1.0 and a blank disagreement mask. These numbers measure agreement between
engines on this image.

## Run the model

The [live inference project](run_inference.json) uses the same FCN-ResNet50
ONNX file on OpenCV 5's **New** and **Classic** CPU engines. From this example
folder, run the preparation command once in the Dataflow Python environment.

```powershell
python prepare_model.py
```

This installs the publisher's 141 MB model beside the checked-in contracts.
If you already have that exact file, use `--from-file path/to/model.onnx`.
The script checks the published size and SHA-256 before saving it. Open
[run_inference.json](run_inference.json) and run once. Graph execution uses the
local model. The default `project.json` runs offline with the included PNGs.

The graph resizes the square photo to 384 × 384 and normalizes RGB with the
FCN model card's channel means and standard deviations. It feeds the named
`out` head to the semantic decoder and maps the winning class IDs back to
the 512 × 512 source grid. The smaller input size keeps this CPU comparison
compact. The two inference branches run sequentially.

Each inference block's **Receipt** shows its configured engine, the model
identity and the tensor shape. The report compares the two label maps from
one photograph. The Classic prediction serves as the comparison reference.

## Sources and reproduction

- [OpenCV FCN conversion tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/dnn/dnn_conversion/pytorch/segmentation/py_to_py_fcn_resnet50.py)
  at 70bf1653, under the [OpenCV Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
  This adaptation starts with a published ONNX artifact and compares the two OpenCV CPU engines.
- [ONNX Model Zoo FCN-ResNet50 opset 12](https://huggingface.co/onnxmodelzoo/fcn-resnet50-12),
  published under Apache 2.0. `prepare_model.py` pins the source revision.
- NASA photograph of Eileen Collins via [scikit-image's astronaut sample](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut),
  documented as public domain. The original scikit-image v0.24.0 PNG is included.

After model preparation, run `python build_example.py` from this folder to
regenerate the graphs, recorded label maps and [provenance](provenance.json).
