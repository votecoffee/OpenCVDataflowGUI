# Recursive gradient comparison

Open [recursive_gradients.json](recursive_gradients.json) and choose
**Run Once**. The two rectangles provide known rising and falling boundaries
on both axes. Each branch publishes signed float32 **Dx** and **Dy** fields,
gradient magnitude and an 8-bit magnitude preview.

| Filter | X peak at rising and falling edges | Y peak at rising and falling edges |
| --- | ---: | ---: |
| Deriche | +121.00 / −121.00 | +141.00 / −141.00 |
| Paillou | +75.43 / −75.43 | +87.90 / −87.90 |

Every measured peak was within **0.5 pixels** of its boundary, and the
perpendicular response stayed below 0.01 at all four probes. The X
measurements use row 39 at the left rectangle's sides. The Y measurements
use column 115 at the right rectangle's top and bottom. Each filter has its
own response scale. Apply image thresholds in that filter's units.

The Deriche block is under **OpenCV → Extended Image Processing → Edges**.
It adds replicated borders around the native recurrences, then crops back to
the original image grid. [Deriche's recursive filter paper](https://www.fit.vut.cz/person/ibarina/public/papers/Deriche1987.pdf)

The Paillou block is under **Custom → Image processing → Edges**. Its
default **SciPy** backend implements the Paillou recurrence with constant
continuation at the borders. The optional **OpenCV** backend calls the
native axes, crops padded borders and converts the output to this block's
rising-edge polarity. The native backend was verified against SciPy on
signed and unsigned samples, float input, single rows and columns, and
color images with alpha.
[Paillou's step-edge paper](https://perso.telecom-paristech.fr/angelini/SI241/papers_for_project/Paillou.pdf)
and [OpenCV Paillou source](https://github.com/opencv/opencv_contrib/blob/5.0.0/modules/ximgproc/src/paillou_filter.cpp).

Color images produce a signed response per color channel. The derivatives
ignore alpha. The output mask and region select where to publish results
and leave the neighborhood calculation intact. The rectangle branch shows
zero response outside its selection.

## Native backend setup

OpenCV 5.0.0 exports the Paillou axes through its C++ contrib SDK. For the
standard Python wheel, build the optional bridge against an SDK containing
`ximgproc` and set its location in the application's environment. The bridge
and the installed `cv2` must report the same OpenCV version. The Windows
x64 commands below use an SDK built with Visual Studio 2022. Adjust the SDK
path and put its matching runtime DLLs beside the compiled bridge.

```powershell
$sdk = "C:/path/to/opencv-contrib-sdk"
$build = ".local/paillou-bridge"
cmake -S native/paillou -B $build -G "Visual Studio 17 2022" -A x64 "-DOpenCV_DIR=$sdk"
cmake --build $build --config Release
Copy-Item "$sdk/x64/vc17/bin/opencv_*500.dll" "$build/Release/"
$env:OPENCV_DATAFLOW_PAILLOU_BRIDGE = (Resolve-Path "$build/Release/ocvdf_paillou.dll").Path
opencv-dataflow
```

Open the example, set the Paillou **Backend** to **opencv**, apply the setting
and run it. For a headless check, run
`python -m pytest -q tests/test_recursive_gradients.py` from the checkout
with the bridge environment set. Builds that expose both Paillou Python axes
can use the same backend directly.

The OpenCV backend pads to let the native recurrence settle. As Omega
approaches Alpha the padding grows. The block caps the padded image at
4,194,304 pixels. The SciPy backend handles the same constant continuation
through initial filter state, so it can also process configurations whose
native padding would exceed that budget.

On the Windows test machine the median block time for a synthetic
640×480 uint8 color image was 111 ms with SciPy and 42 ms with OpenCV.
This measures five block executions after warmup with the default
Alpha and Omega, including padding and output creation.

The graph, generator and step image are original MIT assets. Rebuild them
from the repository root with the example builder.

    python "examples/opencv tools/recursive_gradients/build_example.py" --output "examples/opencv tools/recursive_gradients"
