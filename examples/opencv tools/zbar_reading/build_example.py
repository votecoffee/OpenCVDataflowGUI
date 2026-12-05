"""Generate an original QR and linear code chart and its ZBar graph."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def build(output):
    project = output / "zbar_reading.json"
    assets = output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    canvas = np.full((520, 900), 255, dtype=np.uint8)
    for name, value, x, y, scale in (
        ("QRCode", "ZBAR-QR-42", 40, 50, 7),
        ("Code128", "LOT-042", 300, 35, 3),
        ("EAN13", "5901234123457", 525, 45, 3),
        ("UPCA", "036000291452", 525, 280, 3),
    ):
        barcode = zxingcpp.create_barcode(value, getattr(zxingcpp.BarcodeFormat, name))
        tile = np.asarray(zxingcpp.write_barcode_to_image(barcode, scale=scale))
        if name == "Code128":
            tile = cv2.rotate(tile, cv2.ROTATE_90_CLOCKWISE)
        h, w = tile.shape
        canvas[y : y + h, x : x + w] = tile
    if not cv2.imwrite(str(assets / "barcode_chart.png"), canvas):
        raise OSError("Could not save the barcode chart")

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "source",
            "Load the barcode chart",
            [0, 210],
            path="assets/barcode_chart.png",
            path_base="project",
            color_format="gray",
        )
        all_codes = add(
            "inspect.read_zbar",
            "all_codes",
            "Read four symbols with ZBar",
            [340, 85],
            minimum_reads=4,
        )
        retail = add(
            "inspect.read_zbar",
            "upca",
            "Read the explicit UPC-A",
            [340, 330],
            format="UPCA",
        )
        retail.set_graphics_mode("off")
        for reader in (all_codes, retail):
            reader.exposed_inputs = ["image"]
            graph.connect(source.id, "image", reader.id, "image")
        strip = add("output.filmstrip_image", "filmstrip", "Review symbols", [690, 85])
        graph.connect(source.id, "image", strip.id, "image")
        note = add("layout.comment", "credit", "ZBar reads QR and linear codes", [0, -110])
        note.node_size = "large"
        note.description = (
            "Original barcode chart by OpenCVDataflowGUI contributors (MIT). "
            "Use the four-symbol block to see the rotated Code 128. "
            "The UPC-A block returns its twelve-digit retail value."
        )
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise ValueError(checked["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
