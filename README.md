# OpenCVDataflowGUI

![PCB inspection in OpenCVDataflowGUI, showing the node graph, pass results and measurement overlay](docs/images/editor-pcb.png)

[**Download for Windows x64**](https://github.com/votecoffee/OpenCVDataflowGUI/releases/latest/download/OpenCVDataflowGUI-Windows-x64.zip)
· [Watch the PCB inspection demo](#pipeline-demo)

Build and run machine vision pipelines in a desktop node editor. Connect OpenCV
tools, inspect intermediate results, and extend the toolbox with Python plugins.

## Table of Contents

- [Install](#install)
- [Usage](#usage)
- [Architecture](#architecture)
- [Plugins](#plugins)
- [Application development](#application-development)
- [Maintainers](#maintainers)
- [Contributing](#contributing)
- [License](#license)

## Install

### Portable Windows download

[Download the ZIP](https://github.com/votecoffee/OpenCVDataflowGUI/releases/latest),
extract the entire archive, and open **OpenCVDataflowGUI.exe**. The package
includes Python and OpenCV 5 contrib. See the [portable package guide](docs/windows-portable.md).

### Python development setup

Requires **Python 3.14 or newer** and **OpenCV 5 contrib**. The Windows development
environment uses Python **3.14.3** and OpenCV **5.0.0**
(`opencv-contrib-python` **5.0.0.93**).

From the repository root on Windows:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\opencv-dataflow.exe
```

On macOS or Linux, create the environment with `python3.14 -m venv .venv`,
install with `.venv/bin/python -m pip install -e .`, and launch
`.venv/bin/opencv-dataflow`.

Optional [OpenEXR image I/O](docs/openexr-codecs.md) supports floating-point EXR files and buffers.

Optional [scikit-image measurements and thresholding](docs/scikit-image.md)
use `python -m pip install -e ".[skimage]"` in the application environment.

Optional [SimpleITK medical images and metadata](docs/simpleitk.md) use
`python -m pip install -e ".[simpleitk]"` and a separate **SimpleITK** toolbox group.

Optional [ROS 2 Lyrical / Fast DDS](docs/ros2.md) image, point-cloud and data blocks use a
separately configured ROS Python runtime under **Industrial integration → ROS 2**.
[CameraInfo conversion and ROI/binning-aware rectification](docs/ros2-rectification.md),
[static calibration reuse](docs/ros2-static-camera.md),
[timestamp pairing](docs/ros2-time-pairing.md) and registered RGB-D validation
connect acquisition to the existing calibrated 3D tools.
Optional [pose/TF and run identity tools](docs/ros2-poses-tf.md) preserve frame
direction and check acquisition time and run/reset context.

## Usage

The editor opens a synthetic inspection demo. Press **Run once** (F5) to see its
results. To build your own small project:

1. Choose **File → New**. Search for **Demo image**, **Grayscale**, **Threshold**,
   and **Find contours** in the left toolbox and drag them onto the canvas.
2. Connect the image outputs to the next block's image input in that order. Choose
   **Workspace → Auto arrange blocks** to organize the graph.
3. Set **Find contours > Min area** to `1000` and click **Apply configuration**.
   Run the graph, then adjust **Threshold**. Use **Live results** or **Run block**
   to preview eligible edits using the last input. Apply the changes to keep them.
4. Run again and select **Find contours**. Use the **Results** tab to inspect
   images and measurements. Double-click a result image or use **Pop out…** for
   closer review. Double-click a block for a larger editor with configuration
   and results side by side. Save the graph with **File → Save**. After an
   interrupted session, use **File → Recover autosaved project…**.

**Run all** replays recorded sequences once from the start, or runs the job once
when there is no sequence. **Continuous** loops the recordings until **Stop**.
The status bar shows the active mode. For a deployed inspection, use the
[operator runtime](docs/operator-runtime.md) with its own run controls and ticket history.

Use **Program → Settings and scripts…** for [startup/run/shutdown hooks and managed services](docs/program-lifecycle.md), including self-starting ROS demos.

Use **File → Browse examples…** to find runnable projects by inspection subject
or expected result. The [example catalog](examples/README.md) also lists the
projects. See the [workflow guide](docs/workflow-guide.md) for editor,
inspection and runtime details.
Use [camera health monitoring](docs/camera-health.md) to train fixed-reference
position, lighting and focus checks with warning/alarm limits.
Use [connection health monitors](docs/connection-health.md) for independent ROS,
MQTT, PLC and robot status with warning/alarm outputs and grouped diagnostics.
Registered scans can use [multiband mosaics](docs/multiband-mosaics.md) for full
images or bounded tiles while retaining source depth and coverage information.
Use [multipage TIFF buffers](docs/multipage-memory.md) to pass ordered image
groups with per-page tickets and coordinate metadata through graph connections.

### Pipeline demo

![A 22-second PCB inspection showing the input, crop, threshold mask, measurement and histogram](docs/images/pipeline.gif)

[Run the PCB project](examples/demos/starter_inspection/README.md)
· [VisA photograph credits and license](examples/assets/showcase/SOURCES.md#visa-pcb-photographs)
· [Project logo](docs/images/dataflow-logo.png)
· [GitHub social preview](docs/images/social-preview.png)

## Architecture

- **Graph and scheduling.** Blocks declare typed input and output ports. The
  scheduler runs a block when its dependencies are ready. Independent branches
  can run concurrently, with serial execution available for predictable ordering.
  Buffered stream blocks drain their remaining output before finite playback stops.
- **Branching and merging.** One output can feed multiple consumers. Split and
  decision blocks route work, while Join and input coordination can match
  ticketed results before a downstream block runs. A ToolBlock packages a
  subgraph behind reusable public ports.
- **Connections and failures.** The editor checks port compatibility and rejects
  cycles and duplicate incoming wires. Supported conversions are applied
  automatically, with runtime checks for constraints such as numeric range or
  image format. Block exceptions are recorded as errors and skip dependent
  work. Inspection failures can still emit results for downstream decisions.
- **Extensions and persistence.** Trusted Python plugins register blocks against
  the same runtime contract as built-in tools. Projects save graph configuration,
  layout, and ToolBlock definitions. The Qt editor receives result snapshots
  from a separate execution graph.

[Architecture and extension contracts](docs/architecture.md) · [Control flow](docs/control-flow.md)

## Plugins

Save this example as `count_pixels.py` to define a block with an image input
and a numeric output.

```python
from opencv_dataflow.core import Block, Port, Result


class CountPixels(Block):
    type_id = "example.count_pixels"
    title = "Count pixels"
    inputs = (Port("image"),)
    outputs = (Port("count", "number"),)

    def process(self, inputs):
        height, width = inputs["image"].shape[:2]
        return Result({"count": height * width})


def register(registry):
    registry.register(CountPixels)
```

Choose **File → Load Python plugin…** and select the file. Add **Count pixels**
from **User**, connect an image, and run the graph. Load the plugin before opening
a saved project that uses it. The headless runner accepts `--plugin count_pixels.py`.
Load Python code only from sources you trust.

**Simple Plugins** ship with the app and load automatically when you add their
blocks or open their projects, including the recorded-input example blocks.
No separate plugin-loading step is needed. Model weights, external workers and
live services retain their own setup. See [loading and versions](docs/simple-plugin-loading.md)
and the [Simple Plugins examples](<examples/Simple Plugins/README.md>).

The [bin-to-grid example](<examples/Simple Plugins/bin_picking/bin_to_grid/README.md>)
includes a six-pick UR5e/MoveIt simulation and offline source-image/colored-cloud
review. Its native run completed 37 arm trajectories and six released grid
placements; grasp assistance and privileged collision geometry are explicit.

[Runnable plugin example](examples/user_tools/custom_invert/README.md) · [Plugin dialog API](docs/plugin-dialogs.md)

Plugins can provide their own configuration or training dialogs. The dialog API
can capture several processed inputs together, preserving their images, point
clouds and metadata for training in a plugin worker.

## Application development

Coding chats can discover blocks, edit and validate saved graphs, run offline
inspections, and export result previews through the **JSON CLI and Python API**.
Two included skills cover application planning and reusable plugin development.
See the [assistant setup guide](docs/assistant-development.md) and
[documentation map](docs/README.md).

## Maintainers

[@votecoffee](https://github.com/votecoffee)

## Contributing

See the [contribution guide](CONTRIBUTING.md) for local checks and extension
conventions, and the [roadmap](docs/roadmap.md) for planned work.

## License

[MIT](LICENSE) © 2026 votecoffee.

The bundled [Noto Sans font](src/opencv_dataflow/fonts/README.md) uses the
SIL Open Font License 1.1.

Bundled [Simple Plugin packages](src/opencv_dataflow/simple_plugin_wheels/README.md)
retain their embedded MIT/Apache-2.0 licenses and third-party notices.

The [medical MRI/annotation example assets](<examples/SimpleITK Tools/assets/msd_hippocampus/README.md>)
retain their source's CC BY-SA 4.0 license.
