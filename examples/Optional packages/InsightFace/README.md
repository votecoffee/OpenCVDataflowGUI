# InsightFace examples

Set up the [isolated InsightFace environment](../../../docs/insightface-detection.md#runtime-setup).

## Detect a face in a real photograph

[astronaut_scrfd.json](astronaut_scrfd.json) runs the trained SCRFD-500MF detector
on NASA's public-domain portrait of astronaut Eileen Collins, distributed via
scikit-image. The project uses the copy already included under OpenCV Tools.
[Photo provenance](<../../opencv tools/object_landmarks/SOURCES.md>).

Download [buffalo_sc.zip from InsightFace](https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_sc.zip)
if your use is covered by the upstream model's noncommercial research terms.
Run the installer from the repository root with the path to the downloaded archive.
[InsightFace model terms](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md).

```powershell
py -3.14 "examples/Optional packages/InsightFace/install_portrait_model.py" "C:\path\to\buffalo_sc.zip"
```

The installer checks the archive and model SHA-256 and puts the detector in the
ignored `.local/models/insightface/buffalo_sc/` directory. Open the project and
run it in the Debug profile. Look for one face box and five landmark marks in
the **Result** view of the detector. **Count** should be one and **Report**
shows the runtime and model hash. The photograph has no supplied landmark
annotations.

## Check coordinate mapping with the synthetic chart

Open [insightface_scrfd.json](insightface_scrfd.json) and run once.

The authored ONNX fixture emits two preset SCRFD candidates. One maps to the
cartoon and the other falls in network padding. **Count** should be one.
**Collection** should show a box at x=60 with width 40 and five landmarks.
**Report** should show 128×128 network input and 128×65 resized content.
Both the chart and the fixture use the repository's MIT license.

Use this graph to check the setup and source coordinates before selecting
licensed, trained weights. [build_example.py](build_example.py) recreates the
fixture and project in a new folder using the `ml-test` extra.
