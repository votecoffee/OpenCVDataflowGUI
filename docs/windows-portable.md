# OpenCVDataflowGUI for Windows x64

Extract the entire ZIP to a writable folder. Open **OpenCVDataflowGUI.exe** to
start the editor. The ZIP contains Python 3.14, OpenCV 5 contrib, and the
desktop runtime. The launcher is unsigned. Keep the executable beside the
`runtime` folder when moving it.

Press **Run once** to try the built-in graph. To run the included photographed
PCB example, open `examples/demos/starter_inspection/starter_inspection.json`.
Select **Measure the PCB foreground** and open its **Results** tab after the
run. The expected result is one measured foreground component.

You can open a trusted project from PowerShell with
`./OpenCVDataflowGUI.exe "C:\path\to\project.json"`. To use the full Python
development environment and optional integrations, follow the
[repository instructions](https://github.com/votecoffee/OpenCVDataflowGUI#install).
Keep your saved projects outside the app folder so they remain in place when
you extract another release.

## Included software and source

`BUILD-MANIFEST.json` identifies the exact source commit and bundled wheel
versions and hashes. `LICENSE` covers the application; `IMAGE-SOURCES.md`
contains the included PCB photograph's attribution. Python's license is in
`runtime/LICENSE.txt`. The dependency wheels carry license notices in their
`*.dist-info` directories and package directories.

The original Qt for Python and Qt shared libraries reside under
`runtime/Lib/site-packages` as replaceable files. See the
[Qt for Python notices](https://doc.qt.io/qtforpython-6/licenses.html),
[Qt for Python source](https://code.qt.io/cgit/pyside/pyside-setup.git/) and
[Qt 6.12.0 source](https://download.qt.io/official_releases/qt/6.12/6.12.0/submodules/).
The package uses unmodified upstream wheels.

## Build from a checkout

Use Windows x64 Python 3.14 and Visual Studio Build Tools with the C++ desktop
workload. Download the
[Python.org 3.14.11 Windows x64 embeddable ZIP](https://www.python.org/downloads/release/python-31411/).
Use separate writable paths for the wheels, staging and output ZIP.

```powershell
python -m pip wheel --no-deps --wheel-dir app-wheel .
python -m pip download --only-binary=:all: --dest wheels numpy==2.5.4 opencv-contrib-python==5.0.0.93 scipy==1.18.1 PySide6-Essentials==6.12.0 shiboken6==6.12.0 Pillow==13.0.0
python scripts/build_windows_portable.py --python-zip python-3.14.11-embed-amd64.zip --wheelhouse wheels --app-wheel app-wheel/opencv_dataflow_gui-0.1.0-py3-none-any.whl --vs-dev-cmd "<Visual Studio installation>/Common7/Tools/VsDevCmd.bat" --stage portable-stage --output OpenCVDataflowGUI-Windows-x64.zip
```

To refresh the screenshot, animation, logo and social preview on Windows, run
`python scripts/render_release_media.py` from an installed development
environment. It renders the public PCB example in Qt's offscreen mode. The
photograph and its derived previews are CC BY 4.0.
See the [source record](https://github.com/votecoffee/OpenCVDataflowGUI/blob/main/examples/assets/showcase/SOURCES.md#visa-pcb-photographs).
