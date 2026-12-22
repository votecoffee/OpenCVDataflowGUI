"""Build the offline target-grid projects from an optional pinned USGS source tile."""

import argparse
import hashlib
import json
from pathlib import Path

import rasterio as rio
from rasterio.warp import transform as transform_coordinates
from rasterio.windows import Window

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph

HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = "73c9935d3b750c01f19b292760547b8c2db0a1c8beb3ee0aaea375425b713538"
SOURCE_URL = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/"
    "n38w123/USGS_13_n38w123.tif"
)
CENTER = (-122.5965, 37.9235)
SOURCE_SIZE = 280
TARGET_CRS = "EPSG:32610"
TARGET_SIZE = [192, 192]
PITCH = 10


def prepare_crop(tile):
    with tile.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("The USGS tile differs from the recorded source")
    name = "assets/usgs_3dep_mount_tam.tif"
    (HERE / "assets").mkdir(exist_ok=True)
    output = HERE / name
    with rio.open(tile) as source:
        xs, ys = transform_coordinates("EPSG:4326", source.crs, [CENTER[0]], [CENTER[1]])
        row, column = source.index(xs[0], ys[0])
        window = Window(column - SOURCE_SIZE // 2, row - SOURCE_SIZE // 2, SOURCE_SIZE, SOURCE_SIZE)
        grid = source.window_transform(window)
        with rio.open(
            output, "w", driver="GTiff", width=SOURCE_SIZE, height=SOURCE_SIZE, count=1,
            dtype=source.dtypes[0], nodata=source.nodata, crs=source.crs, transform=grid,
            compress="deflate", predictor=3,
        ) as crop:
            crop.write(source.read(1, window=window), 1)
            crop.write_mask(source.read_masks(1, window=window))
            crop.set_band_unit(1, source.units[0] or "m")
        provenance = {
            "publisher": "U.S. Geological Survey",
            "dataset": "3DEP 1/3 arc-second Digital Elevation Model",
            "status": "Public domain",
            "catalog": "https://data.usgs.gov/datacatalog/data/USGS%3A3a81321b-c153-416f-98b7-cc8e5f0e17c3",
            "source_url": SOURCE_URL,
            "source_sha256": SOURCE_SHA256,
            "crop_file": name,
            "crop_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "source_window_col_row_width_height": [int(v) for v in window.flatten()],
            "source_crs": source.crs.to_string(),
            "crop_transform": list(grid)[:6],
            "change": "Windowed DEM samples, original horizontal CRS, and internal validity mask.",
        }
    (HERE / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def build_project(name, window):
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)

    def add(kind, id_, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
        block.name, block.position = title, list(position)
        return block

    x, y = transform_coordinates("EPSG:4326", TARGET_CRS, [CENTER[0]], [CENTER[1]])
    left = round(x[0] / PITCH) * PITCH - TARGET_SIZE[0] * PITCH / 2
    top = round(y[0] / PITCH) * PITCH + TARGET_SIZE[1] * PITCH / 2
    source = add(
        "input.geotiff", "sample", "Read USGS elevation", (0, 140),
        path="assets/usgs_3dep_mount_tam.tif", window=window,
    )
    source.exposed_outputs = ["image", "band_masks"]
    align = add(
        "cv.reproject_geotiff", "align", "Align to the 10 m UTM grid", (315, 80),
        target_crs=TARGET_CRS, target_size=TARGET_SIZE,
        target_transform=[PITCH, 0, left, 0, -PITCH, top],
        resampling="bilinear", minimum_valid_fraction=0.9,
    )
    align.exposed_inputs = ["image", "mask"]
    align.exposed_outputs = ["image", "mask", "info"]
    align.preview_output = "image"
    display = add("cv.normalize", "display", "Stretch valid pixels for review", (630, 80))
    display.exposed_inputs = ["image", "mask"]
    review = add("output.filmstrip_image", "review", "Show aligned elevation", (930, 80))
    judge = add("inspect.final_judgment", "judge", "Record coverage judgment", (630, 305))
    judge.exposed_inputs, judge.exposed_outputs = ["value"], ["judgment"]
    credit = add("layout.comment", "credits", "USGS 3DEP elevation data", (0, 365))
    credit.node_size = "large"
    credit.description = (
        "Public-domain USGS 3DEP DEM near Mount Tamalpais, California. Align the elevation "
        "and validity grid to a fixed 10 m target. The partial-coverage variant reads a "
        "narrower source window and keeps that target definition."
    )
    graph.connect(source.id, "image", align.id, "image")
    graph.connect(source.id, "band_masks", align.id, "mask")
    graph.connect(align.id, "image", display.id, "image")
    graph.connect(align.id, "mask", display.id, "mask")
    graph.connect(display.id, "image", review.id, "image")
    graph.connect(align.id, "info", judge.id, "value")
    graph.save(HERE / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-tile", type=Path, help="Pinned USGS tile to rebuild the crop")
    args = parser.parse_args()
    if args.source_tile:
        prepare_crop(args.source_tile)
    build_project("project.json", [0, 0, 0, 0])
    build_project("partial_coverage.json", [100, 0, 180, 280])
