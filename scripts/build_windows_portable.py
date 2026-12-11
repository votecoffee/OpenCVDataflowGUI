"""Build the portable Windows x64 editor from the current checkout and a pinned wheelhouse."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_PACKAGE = "python-3.14.11-embed-amd64.zip"
PYTHON_HASH = "52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964"
DEPENDENCIES = (
    "numpy==2.5.4",
    "opencv-contrib-python==5.0.0.93",
    "scipy==1.18.1",
    "PySide6-Essentials==6.12.0",
    "shiboken6==6.12.0",
    "Pillow==13.0.0",
)

LAUNCHER_BUILD = r"""@echo off
call "%~1" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b %errorlevel%
rc.exe /nologo launcher.rc
if errorlevel 1 exit /b %errorlevel%
cl.exe /nologo /W4 /MT /O2 launcher.c launcher.res user32.lib ^
    /link /SUBSYSTEM:WINDOWS /OUT:OpenCVDataflowGUI.exe
exit /b %errorlevel%
"""


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_starter_example(source, destination):
    """Ship the public PCB project, its source image and its searchable note."""
    for relative in (
        "demos/starter_inspection/starter_inspection.json",
        "demos/starter_inspection/README.md",
        "assets/showcase/visa-pcb2-0000.png",
    ):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    catalog = Path("demos/PROJECT_NOTES.md")
    link = "(<starter_inspection/starter_inspection.json>)"
    rows = [line for line in (source / catalog).read_text(encoding="utf-8").splitlines()
            if line.startswith("| [") and link in line]
    if len(rows) != 1:
        raise ValueError("Expected one catalog note for the bundled PCB project")
    (destination / catalog).write_text(
        "# Bundled PCB example\n\n"
        "| Project | Inspects or measures | Purpose and expected result |\n"
        "| --- | --- | --- |\n"
        f"{rows[0]}\n",
        encoding="utf-8",
    )


def build(python_zip, wheels, app_wheel, vc, stage, output):
    if sysconfig.get_platform() != "win-amd64" or sys.version_info[:2] != (3, 14):
        raise ValueError("Build with standard Windows x64 CPython 3.14")
    if sha256(python_zip) != PYTHON_HASH:
        raise ValueError(f"Expected the verified Python.org {PYTHON_PACKAGE}")
    if output.exists():
        raise FileExistsError(output)

    stage.mkdir()
    bundle = stage / "OpenCVDataflowGUI"
    runtime = bundle / "runtime"
    runtime.mkdir(parents=True)
    with zipfile.ZipFile(python_zip) as archive:
        archive.extractall(runtime)
    (runtime / "python314._pth").write_text(
        "python314.zip\n.\nLib\\site-packages\nimport site\n",
        encoding="ascii",
    )

    packages = runtime / "Lib" / "site-packages"
    # The app uses QtCore, QtGui and QtWidgets, all present in Essentials.
    # Install the wheel and this explicit subset without the PySide6 meta-wheel.
    report = stage / "pip-report.json"
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--no-index", "--only-binary=:all:",
            "--no-deps", "--no-compile", "--find-links", str(wheels), "--report",
            str(report), "--target", str(packages), str(app_wheel), *DEPENDENCIES,
        ],
        check=True,
    )
    installed = {}
    for distribution in json.loads(report.read_text(encoding="utf-8"))["install"]:
        metadata = distribution["metadata"]
        installed[metadata["name"]] = {
            "version": metadata["version"],
            "sha256": distribution["download_info"]["archive_info"]["hashes"]["sha256"],
        }

    shutil.copy2(ROOT / "scripts/windows_launcher.c", stage / "launcher.c")
    shutil.copy2(ROOT / "docs/images/dataflow-logo.ico", stage / "logo.ico")
    (stage / "launcher.rc").write_text('1 ICON "logo.ico"\n', encoding="ascii")
    (stage / "build-launcher.cmd").write_text(
        LAUNCHER_BUILD, encoding="ascii", newline="\r\n"
    )
    subprocess.run(
        ["cmd.exe", "/d", "/c", "build-launcher.cmd", str(vc)], cwd=stage, check=True
    )
    shutil.copy2(stage / "OpenCVDataflowGUI.exe", bundle)
    shutil.copy2(ROOT / "LICENSE", bundle / "LICENSE")
    shutil.copy2(ROOT / "docs/windows-portable.md", bundle / "README.md")

    copy_starter_example(ROOT / "examples", bundle / "examples")
    (bundle / "IMAGE-SOURCES.md").write_text(
        "# PCB example image\n\n"
        "VisA PCB2 photograph 0000, by Yang Zou, Jongheon Jeong, Latha Pemula, "
        "Dongqing Zhang and Onkar Dabeer. Derived by resizing and letterboxing. "
        "[Publisher](https://registry.opendata.aws/visa/) · "
        "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · "
        "[Source record](https://github.com/votecoffee/OpenCVDataflowGUI/blob/main/"
        "examples/assets/showcase/SOURCES.md#visa-pcb-photographs)\n",
        encoding="utf-8",
    )

    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    manifest = {
        "source_commit": source,
        "python": {"archive": PYTHON_PACKAGE, "sha256": PYTHON_HASH},
        "packages": installed,
    }
    (bundle / "BUILD-MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(bundle.rglob("*")):
            if not path.is_file() or path.is_relative_to(packages / "bin"):
                continue
            archive.write(path, path.relative_to(stage).as_posix())
    print(f"{sha256(output)}  {output.name}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--python-zip", type=Path, required=True)
    cli.add_argument("--wheelhouse", type=Path, required=True)
    cli.add_argument("--app-wheel", type=Path, required=True)
    cli.add_argument("--vs-dev-cmd", type=Path, required=True)
    cli.add_argument("--stage", type=Path, required=True, help="New staging directory")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    build(
        args.python_zip.resolve(strict=True),
        args.wheelhouse.resolve(strict=True),
        args.app_wheel.resolve(strict=True),
        args.vs_dev_cmd.resolve(strict=True),
        args.stage.resolve(),
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
