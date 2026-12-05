"""Generate a rotated, projected GeoTIFF and a window/crop/export graph."""

import argparse
from pathlib import Path

import numpy as np
import rasterio as rio

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph


def make_raster(path):
    rows, columns = np.indices((48, 64))
    values = np.stack(
        (8000 + columns * 600, 4000 + rows * 1000, 18000 + (rows + columns) * 240)
    ).astype(np.uint16)
    values[0, 15:19, 15:20] = 0
    values[1, 20:25, 24:30] = 0
    values[2, 27:32, 32:38] = 0
    transform = rio.Affine(2, 0.35, 500000, 0.45, -3, 4200000)
    with rio.open(
        path,
        "w",
        driver="GTiff",
        width=64,
        height=48,
        count=3,
        dtype="uint16",
        crs="EPSG:32617",
        transform=transform,
        nodata=0,
        compress="deflate",
        tiled=True,
        blockxsize=16,
        blockysize=16,
    ) as raster:
        raster.write(values)
        raster.colorinterp = (
            rio.enums.ColorInterp.red,
            rio.enums.ColorInterp.green,
            rio.enums.ColorInterp.blue,
        )


def build(output):
    project, assets = output / "geotiff_window.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh example destination")
    assets.mkdir(parents=True)
    make_raster(assets / "rotated_grid.tif")

    registry, graph = builtin_registry(), Graph()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, position
        return block

    try:
        source = add(
            "input.geotiff",
            "source",
            "Read projected raster window",
            [0, 115],
            path="assets/rotated_grid.tif",
            bands=[1, 2, 3],
            window=[6, 7, 44, 32],
        )
        source.exposed_outputs = ["image", "mask", "band_masks", "info"]
        crop = dict(x=5, y=4, width=30, height=24)
        pixels = add("cv.crop", "pixels", "Crop the image", [310, 35], **crop)
        validity = add("cv.crop", "validity", "Crop the band masks", [310, 245], **crop)
        writer = add(
            "output.geotiff",
            "writer",
            "Save with projected coordinates",
            [630, 130],
            path="geotiff-window-output.tif",
        )
        writer.exposed_inputs = ["image", "mask"]
        graph.connect(source.id, "image", pixels.id, "image")
        graph.connect(source.id, "band_masks", validity.id, "image")
        graph.connect(pixels.id, "image", writer.id, "image")
        graph.connect(validity.id, "image", writer.id, "mask")
        note = add("layout.comment", "note", "GeoTIFF window and crop", [0, -150])
        note.node_size = "large"
        note.description = (
            "Original synthetic raster (MIT). The output preserves zone 17N, the rotated "
            "pixel grid and per-band nodata. Choose a new output name before running again."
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
