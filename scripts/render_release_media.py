"""Render the public PCB starter in the actual editor without a desktop session."""

import argparse
import os
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontDatabase, QImage
from PySide6.QtWidgets import QApplication, QSplitter

from opencv_dataflow.app import STYLE, MainWindow

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "examples/demos/starter_inspection/starter_inspection.json"
CAPTION = (220, 233, 244)
INK = (19, 30, 45)


def font(size, bold=False):
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts" / filename), size)


def logo():
    rendered = Image.new("RGBA", (1024, 1024))
    draw = ImageDraw.Draw(rendered)
    draw.rounded_rectangle((32, 32, 991, 991), 210, fill="#152335",
                           outline="#304e66", width=16)
    draw.line([(276, 512), (390, 512), (545, 326), (748, 326)],
              fill="#6cdeb9", width=38, joint="curve")
    draw.line([(390, 512), (545, 698), (748, 698)], fill="#78baf4", width=38, joint="curve")
    for x, y, fill in [(276, 512, "#ffca79"), (748, 326, "#6cdeb9"), (748, 698, "#78baf4")]:
        draw.rounded_rectangle((x - 75, y - 75, x + 75, y + 75), 32, fill=fill)
        draw.ellipse((x - 22, y - 22, x + 22, y + 22), fill="#152335")
    return rendered.resize((512, 512), Image.Resampling.LANCZOS)


def social_preview(mark, screenshot):
    card = Image.new("RGB", (1280, 640), INK)
    draw = ImageDraw.Draw(card)
    draw.rectangle((0, 0, 1279, 5), fill="#6cdeb9")
    small = mark.resize((82, 82), Image.Resampling.LANCZOS)
    card.paste(small, (64, 93), small)
    draw.text((64, 214), "OpenCV", font=font(77, True), fill="white")
    draw.text((64, 300), "Dataflow GUI", font=font(64, True), fill="white")
    draw.text((68, 423), "Build and inspect vision pipelines", font=font(27), fill="#a9c5db")
    draw.text((68, 554), "PCB photo by Zou et al. (VisA), CC BY 4.0",
              font=font(19), fill="#a9c5db")
    preview = screenshot.resize((646, 369), Image.Resampling.LANCZOS)
    draw.rounded_rectangle((573, 122, 1227, 499), 15, fill="#476682")
    card.paste(preview, (577, 126))
    return card


def record(output):
    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_QPA_FONTDIR", str(fonts))
    app = QApplication([])
    for filename in ("segoeui.ttf", "segoeuib.ttf"):
        if QFontDatabase.addApplicationFont(str(fonts / filename)) < 0:
            raise RuntimeError(f"Could not load {filename}")
    app.setFont(QFont("Segoe UI", 9))
    app.setApplicationName("OpenCV Dataflow")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.open_path(PROJECT)
    window.resize(1720, 980)
    window.show()
    window.resizeDocks([window.inspector_dock], [410], Qt.Orientation.Horizontal)
    split = window.centralWidget()
    assert isinstance(split, QSplitter)
    split.setSizes([224, 1080])
    app.processEvents()
    # Arrange the same saved graph in a wide layout for the README crop.
    rows = (
        ("starter_source", "starter_crop", "starter_gray", "starter_median", "starter_threshold"),
        ("showcase_source", "starter_histogram", "starter_edges", "starter_morphology",
         "starter_components"),
    )
    for row, names in enumerate(rows):
        for x, block_id in zip((0, 340, 604, 868, 1132), names, strict=True):
            window.scene.nodes[block_id].setPos(x, 310 * row)
    window.view.fit_graph(remember=False)
    app.processEvents()
    frames = []
    durations = []

    def capture():
        app.processEvents()
        data = window.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        return Image.frombytes(
            "RGBA", (data.width(), data.height()), bytes(data.constBits()),
            "raw", "RGBA", data.bytesPerLine()
        ).convert("RGB")

    def select(block_id, results=False):
        window.scene.clearSelection()
        window.scene.nodes[block_id].setSelected(True)
        if results:
            window.inspector.tabs.setCurrentWidget(window.inspector.results_page)

    def frame(caption, duration):
        image = capture().resize((1120, 638), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (1120, 694), INK)
        canvas.paste(image)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 638, 1119, 639), fill="#486d85")
        draw.text((22, 652), caption, font=font(22, True), fill=CAPTION)
        frames.append(canvas.quantize(colors=256, method=Image.Quantize.FASTOCTREE))
        durations.append(duration)

    try:
        select("starter_source")
        frame("Open the PCB inspection example and follow its image connections.", 3400)
        window.start_run(False)
        deadline = time.monotonic() + 20
        while window.runner and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert window.runner is None
        states = {b.name: b.state for b in window.graph.blocks.values()}
        assert "pass" in states.values()
        assert not {"error", "fail", "waiting"}.intersection(states.values()), states
        window.resizeDocks([window.filmstrip_dock], [151], Qt.Orientation.Vertical)
        app.processEvents()
        window.view.fit_graph(remember=False)
        select("starter_source", True)
        frame("Run once. The editor keeps an image and result at each stage.", 3500)
        select("starter_crop", True)
        frame("Inspect the cropped board before continuing to segmentation.", 3500)
        select("starter_threshold", True)
        frame("Compare the threshold mask with the original acquisition.", 3700)
        measure = window.graph.blocks["starter_components"]
        assert measure.state == "pass" and measure.last_result.outputs["count"] == 1
        select(measure.id, True)
        screenshot = capture()
        frame("Review the measured component, its overlay, and the block outputs.", 4900)
        select("starter_histogram", True)
        frame("Inspect a parallel histogram branch from the same image.", 3500)
        output.mkdir(parents=True, exist_ok=True)
        screenshot.save(output / "editor-pcb.png", optimize=True)
        frames[0].save(output / "pipeline.gif", save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, optimize=True)
        mark = logo()
        mark.save(output / "dataflow-logo.png", optimize=True)
        mark.save(
            output / "dataflow-logo.ico",
            sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (256, 256)],
        )
        social_preview(mark, screenshot).save(output / "social-preview.png", optimize=True)
        print(states)
        print(f"GIF duration: {sum(durations)} ms across {len(frames)} frames")
    finally:
        window.shutdown_application()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/images")
    args = parser.parse_args()
    record(args.output)
